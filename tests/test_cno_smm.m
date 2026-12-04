function test_cno_smm()
%TEST_CNO_SMM Run behavioral regressions in MATLAB or GNU Octave.
%   From the repository root: addpath('tests'); test_cno_smm
root = fileparts(fileparts(mfilename('fullpath')));
previousPath = path;
restorePath = onCleanup(@() path(previousPath)); %#ok<NASGU>
addpath(fullfile(root, 'src'));
addpath(root);
previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng)); %#ok<NASGU>
rng(7381, 'twister');

A = randn(28, 50);
xTrue = zeros(50, 1);
xTrue([3 17 44]) = [1; -1.75; 0.6];
b = A*xTrue;
state = rng;
[x, info] = cno_smm(A, b');
assert(isequal(rng, state), 'Solving changed the caller''s random stream.');
assert(isequal(size(x), [size(A,2), 1]), 'Expected a column vector.');
check_recovery(A, b, xTrue, x, info);
xAgain = cno_smm(A, b);
assert(isequal(x, xAgain), 'Default results changed on identical data.');
A32 = single(A);
b32 = A32 * single(xTrue);
[x, info] = cno_smm(A32, b32);
check_recovery(double(A32), double(b32), xTrue, x, info);

% Vary sensor units (scale A and b), then signal units (scale b only).
for scale = [1e-10 1e10]
    [x, info] = cno_smm(scale*A, scale*b);
    check_recovery(scale*A, scale*b, xTrue, x, info);
    [x, info] = cno_smm(A, scale*b);
    check_recovery(A, scale*b, scale*xTrue, x, info);
end
% Change each coefficient's units independently; compare in the original
% coordinates so a large unit cannot conceal a missing support entry.
units = logspace(-4, 4, size(A,2))';
Au = bsxfun(@times, A, units');
[x, info] = cno_smm(Au, b);
check_recovery(A, b, xTrue, units.*x, info);

% Duplicate measurement rows leave the same noiseless sparse solution.
% A zero dictionary column must never receive a coefficient.
Ar = [A; A(3:5,:)];
Ar(:,end) = 0;
[x, info] = cno_smm(Ar, Ar*xTrue);
check_recovery(Ar, Ar*xTrue, xTrue, x, info);
assert(x(end) == 0);

As = sprandn(30, 70, 0.2);
xTrue = zeros(70, 1);
xTrue([6 42]) = [1; -2];
[x, info] = cno_smm(As, As*xTrue);
check_recovery(As, As*xTrue, xTrue, x, info);
[x, info] = cno_smm(As, zeros(30,1));
assert(info.feasible && nnz(x) == 0 && info.residualNorm == 0);
[x, info] = cno_smm(sparse([1 -2 0 3]), 4);
assert(info.feasible && nnz(x) == 1 && abs([1 -2 0 3]*x - 4) < 1e-9);

% All entries and coefficients are representable even though norm(b)
% overflows. Solving and reporting a scaled tolerance must still work.
Ah = 1e308 * eye(4);
bh = 1.2e308 * ones(4,1);
[x, info] = cno_smm(Ah, bh);
assert(info.feasible && isfinite(info.residualTolerance));
assert(norm(x - 1.2*ones(4,1)) < 1e-8);
% Individual dot-product terms can overflow before they cancel.
G = [0.95 0.9 -0.95; 0.2 -0.6 0.5; 0.45 -0.55 0.4];
[x, info] = cno_smm(realmax*G, realmax*sum(G,2));
assert(info.feasible && info.relativeResidual < 1e-9 && norm(x-ones(3,1)) < 1e-8);

% Structured sensing, with additive noise in the measurement space.
% The solver receives only A, the noisy measurements and the norm bound.
n = 64;
rows = randperm(n, 36) - 1;
Ac = sqrt(2/n) * cos((pi/n) * rows(:) * ((0:n-1) + 0.5));
xTrue = zeros(n, 1);
xTrue([9 40 53]) = [1; -0.8; 1.5];
clean = Ac*xTrue;
noiseBound = 0.02 * norm(clean);
noise = randn(size(clean));
b = clean + noiseBound * noise / norm(noise);
[x, info] = cno_smm(Ac, b, struct('noiseBound', noiseBound));
assert(info.feasible && norm(Ac*x - b) <= noiseBound + 100*eps(norm(b)));
assert(norm(x - xTrue) / norm(xTrue) < 0.1, 'Noisy signal recovery failed.');
check_residual(Ac, b, x, info);

% For inconsistent data the residual must reflect the original system.
Ai = [eye(8); zeros(1,8)];
b = [1; zeros(7,1); 0.1];
[x, info] = cno_smm(Ai, b);
assert(~info.feasible && all(isfinite(x)));
check_residual(Ai, b, x, info);

% Known noise bound is expressed in the units of b. Here the irreducible
% disturbance is confined to the measurement orthogonal to the dictionary.
noiseBound = 0.11;
[x, info] = cno_smm(Ai, b, struct('noiseBound', noiseBound));
assert(info.feasible && norm(Ai*x - b) <= noiseBound);
assert(norm(x - [1; zeros(7,1)]) <= noiseBound);
check_residual(Ai, b, x, info);
[x, info] = cno_smm(Ai, b, struct('noiseBound', 2*norm(b)));
assert(info.feasible && nnz(x) == 0);
% Repeated dictionary atoms can appear together in a proposed support.
rng(192, 'twister');
F = randn(8,9);
Ad = [repmat(F(:,1:3),1,6), F(:,4:end)];
bd = randn(8,1);
[x, info] = cno_smm(Ad, bd);
assert(info.feasible && nnz(x) <= 8 && all(isfinite(x)));
[x, info] = cno_smm(Ad, bd, struct('noiseBound', norm(bd)));
assert(info.feasible && nnz(x) == 0);
check_dataset_file();
check_estimated_noise();
fprintf('All CNO-SMM solver regression checks passed.\n');
end

function check_estimated_noise()
rng(557, 'twister');
A = randn(72, 120);
xTrue = zeros(120, 1);
xTrue([9 37 66 103]) = [1; -0.75; 1.25; 0.5];
clean = A*xTrue;
noise = randn(size(clean));
noise = noise * (0.05 * norm(clean) / norm(noise));
b = clean + noise;
options = struct('noiseBound', 'estimate');
originalRng = rng;
[x, info] = cno_smm(A, b, options);
assert(isequal(originalRng, rng) && info.feasible && info.noiseBoundEstimated);
assert(info.residualTolerance > 0.5*norm(noise) && ...
       info.residualTolerance < 2*norm(noise));
estimatedError = norm(x - xTrue) / norm(xTrue);
assert(estimatedError < 0.1);
xKnown = cno_smm(A, b, struct('noiseBound', norm(noise)));
fprintf('5%% noise: estimated/actual bound %.3f, relative errors %.4f (estimated) and %.4f (known).\n', ...
    info.residualTolerance / norm(noise), estimatedError, norm(xKnown-xTrue)/norm(xTrue));
[~, scaledInfo] = cno_smm(sparse(A), 1e-6*b, options);
assert(abs(scaledInfo.residualTolerance / (1e-6*info.residualTolerance) - 1) < 1e-7);
try
    cno_smm(A(1:7,:), b(1:7), options);
catch exception
    assert(strcmp(exception.identifier, 'cno_smm:NoiseEstimationRows'), exception.message);
    return
end
error('Expected a diagnostic when estimating noise with too few rows.');
end

function check_dataset_file()
filename = [tempname, ' recovery.mat'];
A = eye(3);
b = [1 0; 0 -2; 3 0];
save(filename, 'A', 'b', '-v7');
removeFile = onCleanup(@() delete(filename)); %#ok<NASGU>
originalPath = path;
[X, info] = recover_dataset(filename);
assert(strcmp(path, originalPath) && isequal(size(info), [1 2]));
assert(norm(X - b, 'fro') < 1e-10 && all([info.feasible]));

b = [1 0 0];
save(filename, 'A', 'b', '-v7');
[x, info] = recover_dataset(filename, struct('noiseBound', 2));
assert(isequal(x, zeros(3,1)) && isscalar(info) && info.feasible);

A = [3 0];
b = [3 0 -6];
save(filename, 'A', 'b', '-v7');
[X, info] = recover_dataset(filename);
assert(norm(X - [1 0 -2; 0 0 0], 'fro') < 1e-10 && numel(info) == 3);

b = ones(3,2);
save(filename, 'A', 'b', '-v7');
expect_file_error(filename, 'recover_dataset:Dimensions');
save(filename, 'A', '-v7');
expect_file_error(filename, 'recover_dataset:MissingVariables');
end

function expect_file_error(filename, identifier)
try
    recover_dataset(filename);
catch exception
    assert(strcmp(exception.identifier, identifier), exception.message);
    return
end
error('Expected error %s for incompatible MAT file.', identifier);
end

function check_recovery(A, b, xTrue, x, info)
assert(all(isfinite(x)) && info.feasible, 'Expected a feasible finite estimate.');
assert(norm(x - xTrue) / norm(xTrue) < 1e-3, 'Signal recovery failed.');
check_residual(A, b, x, info);
end

function check_residual(A, b, x, info)
residual = norm(A*x - b);
assert(abs(info.residualNorm - residual) <= 100 * eps(norm(b)), ...
    'Reported residual does not match the original measurement units.');
end
