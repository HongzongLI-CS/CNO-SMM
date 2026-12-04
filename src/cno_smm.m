function [x, info] = cno_smm(A, b, options)
%CNO_SMM Recover sparse coefficients from real linear measurements.
%   x = cno_smm(A,b) estimates an n-by-1 signal from an m-by-n dense or
%   sparse matrix A and an m-element vector b. The default assumes
%   noiseless measurements and chooses the support automatically.
%
%   [x,info] = cno_smm(A,b,options) accepts a scalar struct. Options for
%   the default solver are:
%     noiseBound       Absolute bound on norm(A*x-b,2), default 0. Use
%                      'estimate' for independent noise of similar variance.
%     seed             Local random seed (default 1).
%     numModels        Number of swarm members (default 3).
%     stallIterations  Stagnation limit for swarm refinement (default 2).
%     exponentRange    Initial exponent interval (default [-1 -0.2]).
%     decayRange       Exponent multiplier interval (default [1.1 1.6]).
%     mode             'auto' (default) or 'legacy' for the paper solver.
%
%   In auto mode, info reports sparsity, residualNorm, relativeResidual,
%   residualTolerance, feasible, noiseBoundEstimated, method, mode and
%   outerIterations. Residuals and bounds use the input measurement units,
%   except relativeResidual, which is normalized by norm(b).
%
%   See also recover_dataset.

if nargin < 3
    options = struct();
end
if ~isstruct(options) || ~isscalar(options)
    error('cno_smm:Options', 'options must be a scalar structure.');
end
mode = 'auto';
if isfield(options, 'mode')
    mode = validatestring(options.mode, {'auto', 'legacy'}, mfilename, 'mode');
    options = rmfield(options, 'mode');
end
if strcmp(mode, 'legacy')
    [x, info] = cno_smm_legacy(A, b, options);
    info.mode = mode;
    info.residualTolerance = 1e-4;
    return
end

validateattributes(A, {'numeric'}, {'2d','real','finite','nonempty'}, mfilename, 'A');
[m, n] = size(A);
validateattributes(b, {'numeric'}, {'vector','real','finite','numel',m}, mfilename, 'b');
options = auto_options(options);
relativeTolerance = 1e-9;
if isa(A,'single') || isa(b,'single')
    relativeTolerance = max(relativeTolerance, 8 * double(eps('single')));
end
A = double(A);
b = full(double(b(:)));
bScale = max(abs(b));
estimateNoise = ischar(options.noiseBound);
tolerance = 0;
if ~estimateNoise
    tolerance = options.noiseBound;
end
bound = relativeTolerance;
targetLength = 1;
target = b;
if bScale > 0
    target = b / bScale;
    targetLength = norm(target);
    target = target / targetLength;
    bound = max(relativeTolerance, (tolerance / targetLength) / bScale);
    tolerance = max((relativeTolerance * targetLength) * bScale, tolerance);
    if ~estimateNoise && norm(b) <= tolerance
        bound = max(bound, 1);
    end
end
x = zeros(n,1);
method = 'zero';
rounds = 0;
columnMax = full(max(abs(A), [], 1))';
usable = columnMax > 0;
if bScale > 0 && bound < 1
    if any(usable)
        % Unit columns make ranking invariant to each atom's units.
        [D, columnLength] = unit_columns(A(:,usable), columnMax(usable));
    end
    if estimateNoise
        bound = 1;
        if any(usable)
            bound = max(relativeTolerance, cno_estimate_noise(D, target));
        end
        tolerance = (bound * targetLength) * bScale;
        if bound == 1
            tolerance = norm(b);
        end
    end
end
if bScale > 0 && bound < 1 && any(usable)
    [best, pursuit, geometry] = cno_sparse_candidate(D, target, bound);
    method = pursuit.method;
    % With one nonzero a feasible solution is already sparsest. Large
    % sparse problems can use pursuit without forming dense projectors.
    if ~isempty(geometry.A) && ~pursuit.fixedSupport && (nnz(best) > 1 || ~pursuit.feasible)
        savedRng = rng;
        restoreRng = onCleanup(@() rng(savedRng)); %#ok<NASGU>
        rng(double(options.seed), 'twister');
        [best, method, rounds] = cno_refine(D, target, bound, geometry, ...
            best, method, options);
    end
    % Decompose the ratio to avoid overflow when both units are tiny or
    % huge, even if bScale / columnMax alone is outside double range.
    [bm, be] = log2(bScale);
    [am, ae] = log2(columnMax(usable));
    x(usable) = pow2((best ./ columnLength) .* (targetLength * bm ./ am), be - ae);
end
errorVector = A*x - b;
residual = norm(errorVector);
relativeResidual = 0;
if bScale > 0
    relativeResidual = norm(errorVector / bScale) / targetLength;
end
if any(~isfinite(errorVector)) && all(isfinite(x)) && any(x)
    % A partial dot product in A*x can overflow before cancellation. Use
    % the returned coefficients and the equivalent normalized system.
    [xm, xe] = log2(x(usable));
    scaledX = pow2((xm .* columnLength) .* (am ./ (bm * targetLength)), xe + ae - be);
    relativeResidual = norm(D*scaledX - target);
    residual = (relativeResidual * targetLength) * bScale;
end
feasible = residual <= tolerance;
if ~isfinite(residual) || ~isfinite(tolerance)
    feasible = isfinite(relativeResidual) && relativeResidual <= bound;
end
info = struct('mode', mode, 'method', method, 'outerIterations', rounds, ...
    'noiseBoundEstimated', estimateNoise, ...
    'sparsity', nnz(x), 'residualNorm', residual, 'residualTolerance', tolerance, ...
    'relativeResidual', relativeResidual, 'feasible', feasible);
end

function [D, columnLength] = unit_columns(A, columnMax)
% Scale before squaring so large and small unit conversions remain safe.
if issparse(A)
    [rows, cols, values] = find(A);
    rows = rows(:);
    cols = cols(:);
    scaled = values(:) ./ columnMax(cols);
    columnLength = sqrt(accumarray(cols, scaled.^2, [size(A,2), 1]));
    D = sparse(rows, cols, scaled ./ columnLength(cols), size(A,1), size(A,2));
else
    D = bsxfun(@rdivide, A, columnMax');
    columnLength = sqrt(sum(D.^2, 1))';
    D = bsxfun(@rdivide, D, columnLength');
end
end

function options = auto_options(options)
defaults = struct('numModels', 3, 'stallIterations', 2, 'seed', 1, ...
    'exponentRange', [-1 -0.2], 'decayRange', [1.1 1.6], 'noiseBound', 0);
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
if ischar(options.noiseBound) || isstring(options.noiseBound)
    options.noiseBound = validatestring(options.noiseBound, {'estimate'}, mfilename, 'noiseBound');
else
    validateattributes(options.noiseBound, {'numeric'}, {'real','scalar','finite','nonnegative'});
    options.noiseBound = double(options.noiseBound);
end
validateattributes(options.exponentRange, {'numeric'}, {'real','finite','vector','numel',2,'<=',0});
validateattributes(options.decayRange, {'numeric'}, {'real','finite','vector','numel',2,'>',1});
if diff(double(options.exponentRange)) <= 0 || diff(double(options.decayRange)) <= 0
    error('cno_smm:Range', 'Sampling intervals must have increasing endpoints.');
end
fields = setdiff(fieldnames(defaults), {'noiseBound'});
for i = 1:numel(fields)
    options.(fields{i}) = double(options.(fields{i}));
end
end
