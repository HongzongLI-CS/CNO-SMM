function bound = cno_estimate_noise(D, y)
%CNO_ESTIMATE_NOISE Estimate a residual norm from out-of-fold prediction.
%   D has unit-norm columns and y has unit norm. Measurements should have
%   independent noise of roughly equal variance, and the signal should be
%   predictable from subsets of rows. Prediction error includes model bias:
%   this is a heuristic for redundant measurements, not a confidence bound.
%   A nearly saturated support, strongly varying row leverage, or off-model
%   signals can inflate the estimate. A measured noise bound is preferable
%   when available.
[m, n] = size(D);
if m < 8
    error('cno_smm:NoiseEstimationRows', ...
        'Estimating noise needs at least 8 measurement rows. Supply a numeric noiseBound for fewer rows.');
end
previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng)); %#ok<NASGU>
rng(1729, 'twister');
permutation = randperm(m);
fold = zeros(m,1);
fold(permutation) = 1 + mod(0:m-1, 4);

% Leave at least half the training rows free for estimating coefficients.
% Cap the incremental QR workspace at 4 million entries (or one column).
steps = min([n, floor((m - ceil(m/4))/2), 64, max(1, floor(4e6/m))]);
pooled = zeros(steps+1,1);
for f = 1:4
    holdout = fold == f;
    pooled = pooled + fit_path(D(~holdout,:), y(~holdout), ...
                               D(holdout,:), y(holdout), steps);
end
% pooled(k+1) sums the squared held-out errors over all m measurements.
% Inflate the selected squared error by an O(1/sqrt(m)) margin for
% finite samples. The norm of y is always attainable by the zero signal.
bound = min(1, sqrt(min(pooled) * (1 + 2/sqrt(m))));
end

function errors = fit_path(A, b, heldA, heldB, steps)
[m, n] = size(A);
lengths = full(sqrt(sum(A.^2,1)))';
available = lengths > 0;
lengths(~available) = 1;

% Incremental QR avoids repeatedly factoring the training submatrix.
% Each proposed atom uses training rows only; held-out target values
% participate solely in the prediction score.
Q = zeros(m,steps);
R = zeros(steps);
projected = zeros(steps,1);
support = zeros(steps,1);
errors = zeros(steps+1,1);
errors(1) = norm(heldB)^2;
residual = b;
k = 0;
floorValue = max(m, n) * eps * norm(b);
while k < steps
    scores = abs(A' * residual) ./ lengths;
    scores(~available) = -inf;
    [gain, atom] = max(scores);
    if gain <= floorValue
        break
    end
    available(atom) = false;
    direction = full(A(:,atom)) / lengths(atom);
    basis = Q(:,1:k);
    coefficients = basis' * direction;
    direction = direction - basis * coefficients;
    correction = basis' * direction;
    direction = direction - basis * correction;
    diagonal = norm(direction);
    if diagonal <= max(m, k+1) * eps
        continue
    end
    R(1:k,k+1) = coefficients + correction;
    k = k + 1;
    R(k,k) = diagonal;
    Q(:,k) = direction / diagonal;
    projected(k) = Q(:,k)' * b;
    support(k) = atom;
    residual = residual - Q(:,k) * projected(k);
    chosen = support(1:k);
    x = (R(1:k,1:k) \ projected(1:k)) ./ lengths(chosen);
    errors(k+1) = norm(heldB - heldA(:,chosen)*x)^2;
end
% A rank-limited fold keeps its final prediction at larger requested sizes.
errors(k+2:end) = errors(k+1);
end
