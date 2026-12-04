function [x, details, geometry] = cno_sparse_candidate(A, b, tolerance)
%CNO_SPARSE_CANDIDATE Find an initial support without specifying sparsity.
%   All acceptance tests and final least-squares fits use A and b. Geometry
%   exposes the retained row-whitened system when dense factors fit.
[m, n] = size(A);
geometry = struct('A', [], 'b', []);
x = zeros(n, 1);
bestResidual = norm(b);
method = 'zero';
if bestResidual > tolerance
    norms = column_norms(A);
    % Economy SVD still allocates dense singular vectors. Bound this work
    % before materializing even a small sparse operator for the search.
    smallEnough = numel(A) <= 4e6 && (~issparse(A) || numel(A) <= 250000);
    if min(m,n) <= 512 && smallEnough
        if m < n
            [V, S, U] = svd(full(A'), 'econ');
        else
            [U, S, V] = svd(full(A), 'econ');
        end
        dimension = min(m,n);
        s = diag(S(1:dimension,1:dimension));
        keep = s > max(m,n) * eps(s(1));
        if any(keep)
            geometry.A = V(:,keep)';
            geometry.b = (U(:,keep)' * b) ./ s(keep);
            if nnz(keep) == n
                fullFit = A \ b;
                [trial, fit] = trim_fit(A, b, norms, tolerance, (1:n)', fullFit);
                % For any feasible z, sigma_min * ||z-fullFit|| cannot
                % exceed tolerance + ||A*fullFit-b||. Thus a sufficiently
                % large coordinate of fullFit must occur in every support.
                guard = max(m,n) * eps * (norm(b) + s(1)*norm(fullFit));
                radius = (tolerance + norm(A*fullFit-b) + guard) / s(end);
                if fit <= tolerance && all(abs(fullFit(trial ~= 0)) > radius)
                    x = trial;
                    details = diagnostics(x, fit, tolerance, 'full-column least squares', true);
                    return
                end
            end
            % In a noisy system full whitening can give the weakest singular
            % modes most of the noise energy. With no directional prior,
            % estimate per-mode coefficient and noise scales from their RMS
            % values, and cap whitening below the resulting crossover.
            corner = (tolerance / norm(b)) * (norm(s) / sqrt(m));
            searchA = geometry.A;
            searchB = geometry.b;
            lowerScale = min(s(keep));
            if corner > lowerScale
                denominator = hypot(s(keep), corner);
                damping = s(keep) ./ denominator;
                searchA = bsxfun(@times, geometry.A, damping);
                searchB = (U(:,keep)' * b) ./ denominator;
                lowerScale = min(denominator);
            end
            [trial, fit, support] = pursuit(A, b, norms, tolerance, ...
                searchA, searchB, lowerScale, true, nnz(keep));
            if cno_better_fit(trial, fit, x, bestResidual, tolerance)
                x = trial;
                bestResidual = fit;
                method = 'row-whitened pursuit';
            end
            % Matching pursuit cannot discard a mistaken early choice.
            % Re-examine crowded supports using subspace pursuit at a few
            % increasing sizes. Its intermediate support must fit in m rows.
            limit = min(floor(nnz(keep)/2), numel(support)-1);
            if limit >= 2 && numel(support) >= nnz(keep)/4
                targets = unique([ceil(limit/2), limit]);
                for k = targets
                    [trial, fit] = refine(A, b, norms, tolerance, ...
                        searchA, searchB, support(1:k));
                    if cno_better_fit(trial, fit, x, bestResidual, tolerance)
                        x = trial;
                        bestResidual = fit;
                        method = 'row-whitened subspace pursuit';
                    end
                end
            end
        end
    end
    % Sensor-domain correlations also provide an independent start; they
    % remain useful when whitening amplifies noise in weak singular modes.
    maxAtoms = min(m,n);
    if bestResidual <= tolerance
        % Give the alternative path room to select extra atoms and trim
        % them, without expanding a sparse solution into a full basis.
        maxAtoms = min(maxAtoms, 2*nnz(x));
    end
    [trial, fit] = pursuit(A, b, norms, tolerance, A, b, 1, false, maxAtoms);
    if cno_better_fit(trial, fit, x, bestResidual, tolerance)
        x = trial;
        bestResidual = fit;
        method = 'measurement-space pursuit';
    end
end
details = diagnostics(x, bestResidual, tolerance, method, false);
end

function out = diagnostics(x, residual, tolerance, method, fixedSupport)
out = struct('method', method, 'feasible', residual <= tolerance, ...
    'residualNorm', residual, 'supportSize', nnz(x), 'fixedSupport', fixedSupport);
end

function [x, fit, support] = pursuit(A, b, norms, tolerance, D, y, lowerScale, whitened, maxAtoms)
% Orthogonal matching pursuit; lowerScale * search residual is a lower
% bound for the physical residual attainable with this support.
[rows, n] = size(D);
weights = column_norms(D);
available = weights > 0 & norms > 0;
weights(~available) = 1;
support = zeros(0,1);
r = y;
gradientFloor = max(rows,1) * eps * norm(y);
x = zeros(n,1);
fit = norm(b);
while numel(support) < maxAtoms
    scores = abs(D' * r) ./ weights;
    scores(~available) = -inf;
    [gain, j] = max(scores);
    if gain <= gradientFloor
        break
    end
    available(j) = false;
    support(end+1,1) = j; %#ok<AGROW>
    B = D(:,support);
    coefficients = B \ y;
    r = y - B * coefficients;
    if lowerScale * norm(r) <= tolerance + gradientFloor * lowerScale
        if whitened
            coefficients = A(:,support) \ b;
        end
        fit = norm(b - A(:,support) * coefficients);
        if fit <= tolerance
            [x, fit] = trim_fit(A, b, norms, tolerance, support, coefficients);
            return
        end
    end
end
if ~isempty(support)
    coefficients = A(:,support) \ b;
    [x, fit] = trim_fit(A, b, norms, tolerance, support, coefficients);
end
end

function [x, fit] = refine(A, b, norms, tolerance, D, y, support)
% Subspace pursuit merges correlated atoms into a support, fits the union,
% then retains the largest contributions in unit-column coordinates.
k = numel(support);
weights = column_norms(D);
weights(weights == 0) = inf;
r = y - D(:,support) * (D(:,support) \ y);
for iteration = 1:8
    correlations = abs(D' * r) ./ weights;
    correlations(support) = -inf;
    [~, order] = sort(correlations, 'descend');
    pool = [support; order(1:min(k,numel(order)-k))];
    % A merged pool can contain duplicate or dependent dictionary atoms.
    coefficients = pinv(D(:,pool)) * y;
    contributions = abs(coefficients) .* weights(pool);
    contributions(~isfinite(contributions)) = 0;
    [~, order] = sort(contributions, 'descend');
    next = pool(order(1:k));
    if isequal(sort(next), sort(support))
        break
    end
    residual = y - D(:,next) * (pinv(D(:,next)) * y);
    if norm(residual) >= norm(r)
        break
    end
    support = next;
    r = residual;
end
coefficients = pinv(full(A(:,support))) * b;
[x, fit] = trim_fit(A, b, norms, tolerance, support, coefficients);
end

function [x, fit] = trim_fit(A, b, norms, tolerance, support, coefficients)
[~, order] = sort(abs(coefficients) .* norms(support), 'descend');
[x, fit] = cno_prefix_fit(A, b, tolerance, support(order), coefficients(order));
end

function norms = column_norms(A)
norms = full(sqrt(sum(A.^2,1)))';
end
