function results = benchmark_digits(testFile, includeLegacy)
%BENCHMARK_DIGITS Recover the first real UCI test image of each digit.
%   R = benchmark_digits('optdigits.tes') uses the two-argument solver.
%   R = benchmark_digits('optdigits.tes', true) also runs the legacy solver.
%   Use the unmodified comma-separated test file from UCI dataset 80,
%   Optical Recognition of Handwritten Digits. Columns 1:64 are pixel
%   counts, in file order, and column 65 is the digit label.
%   https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tes
%   Recovery uses the paper's relative signal error threshold of 1e-3.
if nargin < 2
    includeLegacy = false;
end
validateattributes(includeLegacy, {'logical'}, {'scalar'});
data = dlmread(testFile, ',');
if size(data, 2) ~= 65 || any(~isfinite(data(:))) || ...
        ~isequal(unique(data(:,65)), (0:9)')
    error('benchmark_digits:Data', 'Expected 64 pixel columns and labels 0 through 9.');
end

previousPath = path;
restorePath = onCleanup(@() path(previousPath)); %#ok<NASGU>
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'src'));
previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng)); %#ok<NASGU>
rng(1907, 'twister');
A = randn(52, 64) / sqrt(52);
modes = {'auto'};
if includeLegacy
    modes{end+1} = 'legacy';
end

results = struct([]);
fprintf('Digit  Mode     True nnz  Estimated nnz   ||Ax-b||    Signal error   Recovered\n');
for digit = 0:9
    row = find(data(:,65) == digit, 1);
    xTrue = data(row, 1:64)';
    b = A*xTrue;
    for j = 1:numel(modes)
        if strcmp(modes{j}, 'legacy')
            x = cno_smm(A, b, struct('mode', 'legacy'));
        else
            x = cno_smm(A, b);
        end
        relativeError = norm(x - xTrue) / norm(xTrue);
        results(end+1) = struct('digit', digit, 'row', row, 'mode', modes{j}, ...
            'trueNonzeros', nnz(xTrue), 'estimatedNonzeros', nnz(abs(x) > 1e-6), ...
            'residualNorm', norm(A*x - b), 'relativeError', relativeError, ...
            'recovered', relativeError < 1e-3); %#ok<AGROW>
        r = results(end);
        fprintf('%5d  %-7s %8d  %13d   %.3e   %12.3e   %d\n', ...
            digit, r.mode, r.trueNonzeros, r.estimatedNonzeros, ...
            r.residualNorm, r.relativeError, r.recovered);
    end
end
end
