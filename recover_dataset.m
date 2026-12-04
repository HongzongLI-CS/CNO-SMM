function [X, info] = recover_dataset(filename, options)
%RECOVER_DATASET Recover one or more sparse signals from a MAT file.
%   [X,info] = recover_dataset('my_data.mat') reads A and b from the file.
%   For an m-by-n sensing matrix A, store each signal's m measurements
%   in one column of b. X(:,j) and info(j) are the result for b(:,j).
%   A single measurement vector may also be stored as a row when m > 1.
%   No reference signal or known sparsity is needed.
%
%   [X,info] = recover_dataset(filename, options) forwards the same
%   cno_smm options to each solve. For example, for noisy measurements:
%       [X,info] = recover_dataset('my_data.mat', struct('noiseBound', 0.02));
%   The bound is an absolute Euclidean norm for each measurement vector.
if nargin < 2
    options = struct();
end
variables = who('-file', filename);
missing = setdiff({'A', 'b'}, variables);
if ~isempty(missing)
    error('recover_dataset:MissingVariables', ...
        'The MAT file is missing required variable(s): %s.', strjoin(missing, ', '));
end
data = load(filename, 'A', 'b');
m = size(data.A, 1);
b = data.b;
if m > 1 && isrow(b) && numel(b) == m
    b = b(:);
end
if ~ismatrix(b) || isempty(b) || size(b,1) ~= m
    error('recover_dataset:Dimensions', ...
        'b must contain %d measurements per column, one column per signal.', m);
end

previousPath = path;
restorePath = onCleanup(@() path(previousPath)); %#ok<NASGU>
addpath(fullfile(fileparts(mfilename('fullpath')), 'src'));
count = size(b, 2);
X = zeros(size(data.A,2), count);
[X(:,1), first] = cno_smm(data.A, b(:,1), options);
info = repmat(first, 1, count);
for j = 2:count
    [X(:,j), info(j)] = cno_smm(data.A, b(:,j), options);
end
end
