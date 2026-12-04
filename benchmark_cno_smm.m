function results = benchmark_cno_smm(includeLegacy)
%BENCHMARK_CNO_SMM Evaluate defaults on reproducible, generated problems.
%   R = benchmark_cno_smm() runs the two-argument solver on 15 problems.
%   R = benchmark_cno_smm(true) also runs the original solver on the
%   same inputs. These additional solves can take several minutes.
%   Each result records the family, seed, mode, time in seconds,
%   relative signal error, measurement residual, and recovery verdict.
if nargin < 1
    includeLegacy = false;
end
validateattributes(includeLegacy, {'logical'}, {'scalar'});
root = fileparts(mfilename('fullpath'));
previousPath = path;
restorePath = onCleanup(@() path(previousPath)); %#ok<NASGU>
addpath(fullfile(root, 'src'));
previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng)); %#ok<NASGU>

families = {'Gaussian', 'Ill-conditioned', 'Coherent pairs'};
seeds = 211:215;
modes = {'auto'};
if includeLegacy
    modes{end+1} = 'legacy';
end
results = struct([]);
fprintf('36 measurements, 96 columns, 6 nonzeros, seeds 211-215\n');
fprintf('%-16s %-7s %10s %13s %13s %12s\n', ...
    'Matrix family', 'Solver', 'Recovered', 'Median error', 'Median ||r||', 'Median sec');
for family = 1:numel(families)
    for seed = seeds
        rng(seed, 'twister');
        [A, xTrue] = make_problem(family);
        b = A*xTrue;
        for j = 1:numel(modes)
            started = tic;
            if strcmp(modes{j}, 'legacy')
                x = cno_smm(A, b, struct('mode', 'legacy'));
            else
                x = cno_smm(A, b);
            end
            seconds = toc(started);
            relativeError = norm(x - xTrue) / norm(xTrue);
            results(end+1) = struct('family', families{family}, ...
                'seed', seed, 'mode', modes{j}, 'seconds', seconds, ...
                'relativeError', relativeError, 'residualNorm', norm(A*x - b), ...
                'nonzeros', nnz(abs(x) > 1e-6), ...
                'recovered', relativeError < 1e-3); %#ok<AGROW>
        end
    end
    for j = 1:numel(modes)
        rows = results(strcmp({results.family}, families{family}) & ...
                       strcmp({results.mode}, modes{j}));
        fprintf('%-16s %-7s %8d/%d %13.3e %13.3e %12.4f\n', ...
            families{family}, modes{j}, sum([rows.recovered]), numel(rows), ...
            median([rows.relativeError]), median([rows.residualNorm]), median([rows.seconds]));
    end
end
end

function [A, xTrue] = make_problem(family)
m = 36;
n = 96;
k = 6;
base = randn(m, n);
switch family
    case 1
        A = base / sqrt(m);
    case 2
        [U, ~, V] = svd(base, 'econ');
        % MATLAB can retain extra right vectors on wide matrices.
        A = U(:,1:m) * diag(logspace(0, -5, m)) * V(:,1:m)';
    case 3
        first = base(:,1:n/2);
        paired = first + 0.1*base(:,n/2+1:end);
        A = [first, paired] / sqrt(m);
end
support = randperm(n, k);
xTrue = zeros(n, 1);
xTrue(support) = sign(randn(k,1)) .* (0.5 + rand(k,1));
end
