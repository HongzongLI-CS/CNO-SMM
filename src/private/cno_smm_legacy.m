function [x, info] = cno_smm_legacy(A, b, options)
%CNO_SMM_LEGACY Recover a sparse signal from real-valued measurements A*x = b.
%   x = cno_smm(A,b) runs the three-loop CNO-SMM experiment solver.
%   [x,info] = cno_smm(A,b,options) accepts the following optional fields:
%     numModels       number of swarm members (default 5)
%     stallIterations stagnation parameter M (default 10). The original
%                     experiment stops after more than M stagnant rounds.
%     seed            random seed for this call (default 1)
%     exponentRange   interval for the initial power p (default [-1 -0.2])
%     decayRange      interval for the multiplier eta (default [1.1 1.6])
%   The returned info contains outerIterations, sparsity, residualNorm,
%   and feasible (residualNorm <= 1e-4).

if nargin < 3
    options = struct();
end
validateattributes(A, {'double'}, {'2d','real','finite','nonempty'}, mfilename, 'A');
[m, n] = size(A);
validateattributes(b, {'double'}, {'vector','real','finite','numel',m}, mfilename, 'b');
b = b(:);
defaults = struct('numModels', 5, 'stallIterations', 10, 'seed', 1, ...
    'exponentRange', [-1 -0.2], 'decayRange', [1.1 1.6]);
if ~isstruct(options) || ~isscalar(options)
    error('cno_smm:Options', 'options must be a scalar structure.');
end
unknown = setdiff(fieldnames(options), fieldnames(defaults));
if ~isempty(unknown)
    error('cno_smm:Options', 'Unknown option "%s".', unknown{1});
end
missing = setdiff(fieldnames(defaults), fieldnames(options));
for i = 1:numel(missing)
    options.(missing{i}) = defaults.(missing{i});
end
validateattributes(options.numModels, {'numeric'}, {'real','scalar','integer','positive','finite'});
validateattributes(options.stallIterations, {'numeric'}, {'real','scalar','integer','nonnegative','finite'});
validateattributes(options.seed, {'numeric'}, {'real','scalar','integer','>=',0,'<=',2^32-1});
validateattributes(options.exponentRange, {'numeric'}, {'real','finite','vector','numel',2,'<=',0});
validateattributes(options.decayRange, {'numeric'}, {'real','finite','vector','numel',2,'>',1});
if diff(options.exponentRange) <= 0 || diff(options.decayRange) <= 0
    error('cno_smm:Range', 'Sampling intervals must have increasing endpoints.');
end

% Each solve uses its own reproducible stream without changing the caller's.
previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng)); %#ok<NASGU>
rng(options.seed, 'twister');
numModels = options.numModels;
velocity = 2 * rand(n, numModels) - 1;
positions = randn(n, numModels);
personalBest = zeros(n, numModels);
personalScore = inf(1, numModels);
globalScore = inf;
stalled = 0;
rounds = 0;
residualTolerance = 1e-4;

while true
    rounds = rounds + 1;
    for i = 1:numModels
        p = diff(options.exponentRange) * rand + options.exponentRange(1);
        eta = diff(options.decayRange) * rand + options.decayRange(1);
        candidate = middle_loop(A, b, positions(:,i), p, eta, residualTolerance);
        positions(:,i) = candidate;
        score = nnz(candidate);
        if score < personalScore(i)
            personalScore(i) = score;
            personalBest(:,i) = candidate;
        end
    end
    [score, bestIndex] = min(personalScore);
    if score < globalScore
        globalScore = score;
        x = personalBest(:,bestIndex);
        stalled = 0;
    else
        stalled = stalled + 1;
    end
    if stalled > options.stallIterations
        break
    end

    globalBest = repmat(x, 1, numModels);
    diversity = norm(positions - globalBest, 'fro') / (numModels * n);
    if diversity < 1e-3
        % The experiment perturbs the swarm when its diversity collapses.
        scale = exp(rounds / 1000);
        psi = -2.5 * scale + 5 * scale * rand(n, numModels);
        wave = (1 / sqrt(scale)) * exp(-((psi / scale).^2) / 2) .* cos(5 * (psi / scale));
        positions = positions + (wave > 0) .* wave .* (1 - positions);
        positions = positions + (wave < 0) .* wave .* positions;
        velocity = rand(n, numModels) - 1;
        personalScore(:) = inf;
        personalBest(:) = 0;
    else
        velocity = velocity + rand(n, numModels) .* (personalBest - positions) ...
                            + rand(n, numModels) .* (globalBest - positions);
        positions = positions + velocity;
    end
end
residual = norm(A*x - b);
info = struct('outerIterations', rounds, 'sparsity', nnz(x), ...
    'residualNorm', residual, 'feasible', residual <= residualTolerance);
end

function x = middle_loop(A, b, x, p, eta, tolerance)
[m, n] = size(A);
for iteration = 1:10000
    [w1, w2] = power_weights(x, p, iteration);
    active = find(~isinf(w2) & abs(x) > 0);
    Aactive = A(:,active);
    % Augmented KKT system from Eq. (20); multipliers have zero L1 weight.
    C = [diag(w2(active)), Aactive'; Aactive, zeros(m)];
    d = [zeros(numel(active),1); b];
    state = weighted_l1(C, d, [w1(active); zeros(m,1)], [x(active); zeros(m,1)]);
    x = zeros(n,1);
    x(active) = state(1:numel(active));
    if norm(A*x - b) > tolerance || isempty(active)
        break
    end
    p = p * eta;
    if isinf(p)
        break
    end
end

% Restore measurement feasibility by adding the most correlated unused
% column and refitting the coefficients on the extended support.
support = find(abs(x) > 1e-6);
for step = 1:n
    residual = b - A*x;
    if norm(residual) <= tolerance
        break
    end
    correlations = abs(A' * residual);
    correlations(support) = -inf;
    [~, j] = max(correlations);
    support = unique([support; j]);
    x = zeros(n,1);
    x(support) = A(:,support) \ b;
    if numel(support) == n
        break
    end
end
end

function [w1, w2] = power_weights(x, p, iteration)
% Numerical weight and pruning rules used in the experimental implementation.
n = numel(x);
magnitude = abs(x);
smallWeight = (sum(magnitude < 1e-4) / n)^((1-p)/p);
finitePower = ~isinf(magnitude.^(p-1));
w1 = smallWeight * ones(n,1);
w1(finitePower) = magnitude(finitePower).^(p-1) .* ...
    ((1/n) * sum(magnitude(finitePower).^p)).^(1/p-1);
w1(isnan(w1)) = 0;

squared = x.^2;
large = squared > 1e-4;
denominator = ((1/n) * sum(squared(large).^p))^(1-1/p);
w2 = smallWeight * ones(n,1);
w2(large) = squared(large).^(p-1) / denominator;
w2(isnan(w2)) = smallWeight;
if iteration > 20
    [~, order] = sort(magnitude);
    w2(order(1:min(iteration - 20, n))) = inf;
end
end

function x = weighted_l1(C, d, weights, initial)
% A nonsingular square KKT system has a unique feasible solution.
if rank(C) == size(C,1)
    x = C \ d;
    return
end
inverse = C' * pinv(C*C');
P = inverse * C;
q = inverse * d;
I = eye(size(C,2));
clip = @(z) min(max(z, -weights), weights);
z = initial;
previousResidual = inf;
for iteration = 1:100
    z = (I - P)*z - (I - 2*P)*clip(z) + q;
    x = z - clip(z);
    residual = norm(C*x - d);
    if previousResidual - residual < 1e-4
        break
    end
    previousResidual = residual;
end
support = find(abs(x) > 1e-6);
if ~isempty(support)
    coefficients = refit_independent_columns(C(:,support), d);
    x = zeros(size(x));
    x(support) = coefficients;
end
end

function coefficients = refit_independent_columns(B, d)
% Match the experiment's QR rank estimate and random tie breaking.
[m, k] = size(B);
[~, R] = qr(B, 0);
diagonal = abs(diag(R));
scale = max(max(diagonal), 1);
tolerance = max(m,k) * eps(scale);
if sum(diagonal > tolerance * scale) == k
    coefficients = B \ d;
    return
end
permutation = randperm(k);
shuffled = B(:,permutation);
[~, R, pivots] = qr(shuffled, 'vector');
diagonal = abs(diag(R));
independent = sum(diagonal > tolerance * max(max(diagonal), 1));
keep = pivots(1:independent);
coefficients = zeros(k,1);
if independent > 0
    coefficients(permutation(keep)) = shuffled(:,keep) \ d;
end
end
