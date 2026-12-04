function results = demo_cno_smm(options)
%DEMO_CNO_SMM Run CNO-SMM on three archived compressed-sensing problems.
%   results = demo_cno_smm() returns each estimate and its metrics. Each call
%   to the solver uses only the sensing matrix A and the measurements b.
%   demo_cno_smm(struct('mode','legacy')) reruns the original defaults.

if nargin < 1
    options = struct();
end
root = fileparts(mfilename('fullpath'));
originalPath = path;
restorePath = onCleanup(@() path(originalPath)); %#ok<NASGU>
addpath(fullfile(root, 'src'));
cases = {'problem_id_4', 'trial1_n300_m50_k10_ill_conditioned', ...
         'trial1_n300_m100_k10'};
results = struct([]);

fprintf('%-39s %-8s %5s %12s %12s %11s\n', ...
    'Dataset', 'Estimate', 'nnz', '||Ax-b||', 'Rel. error', 'Recovered?');
for i = 1:numel(cases)
    data = load(fullfile(root, 'data', [cases{i} '.mat']));
    started = tic;
    x = cno_smm(data.A, data.b, options);
    results(i).seconds = toc(started);
    results(i).dataset = cases{i};
    results(i).x = x;
    results(i).fresh = metrics(data, x);
    results(i).archived = metrics(data, data.x_reference);
    print_row(cases{i}, 'fresh', results(i).fresh);
    print_row('', 'archived', results(i).archived);
end
end

function out = metrics(data, x)
out.nonzeros = nnz(abs(x) > 1e-6);
out.residual = norm(data.A * x - data.b);
out.relative_error = norm(x - data.x_true) / norm(data.x_true);
out.recovered = out.relative_error < 1e-3;
end

function print_row(name, estimate, out)
if out.recovered
    verdict = 'yes';
else
    verdict = 'no';
end
fprintf('%-39s %-8s %5d %12.4e %12.4e %11s\n', ...
    name, estimate, out.nonzeros, out.residual, out.relative_error, verdict);
end
