# CNO-SMM

Recover a sparse signal from a real sensing matrix `A` and measurements `b` in MATLAB or GNU Octave. The default solver chooses the support from the data. It needs no training set, known sparsity, ground truth or toolbox.

Hongzong Li, Jun Wang, Hangjun Che and Dapeng Oliver Wu, “Compressed Sensing via Sequential Majorization-Minimization and Collaborative Neurodynamic Optimization,” *IEEE Transactions on Neural Networks and Learning Systems*, vol. 37, no. 12, pp. 7340–7353, 2026. [Paper (DOI)](https://doi.org/10.1109/TNNLS.2026.3710065)

## Run on your data

From the repository root, run one command on a MAT file containing `A` and `b`.

```matlab
[X, info] = recover_dataset('my_data.mat');
```

Each **row of A** is a measurement and each **column of A** corresponds to an unknown coefficient. For an `m`-by-`n` matrix, supply an `m`-element vector to recover one `n`-element signal. To recover multiple signals measured with the same matrix, store their measurements as the columns of `b`. Then `X(:,j)` and `info(j)` describe signal `j`. To try a file immediately, use `recover_dataset('data/trial1_n300_m50_k10_ill_conditioned.mat')`.

If the arrays are already in memory or the file uses different variable names, call the solver directly. Dense and sparse real matrices are supported. The solver works in double precision and converts the result back to the coefficient units of your input.

```matlab
addpath('src');
d = load('my_experiment.mat');
[x, info] = cno_smm(d.Phi, d.y);
disp([info.sparsity, info.residualNorm, info.residualTolerance, info.feasible]);
```

If the signal is sparse in a basis `Psi` and the sensor measures `Phi * signal`, pass `Phi * Psi` as the sensing matrix and reconstruct the physical signal with `signal = Psi * x`.

### Choose the measurement model

| Your measurements | Call |
| --- | --- |
| Noiseless, or rounded only at working precision | `cno_smm(A,b)` |
| Independent, roughly equal-variance sensor noise, level unknown | `cno_smm(A,b,struct('noiseBound','estimate'))` |
| A calibrated upper bound `delta` on the Euclidean norm of the measurement error | `cno_smm(A,b,struct('noiseBound',delta))` |

The same options work as the second argument to `recover_dataset`. Use the absolute noise norm in the units of `b`. The estimate option selects a residual budget by predicting held-out measurement rows and needs at least eight rows for a nonzero problem. This estimate includes prediction error if the signal is hard to recover from partial measurements. A calibrated bound is preferable for correlated sensor errors or measurements whose rows have distinct roles.

The noiseless tolerance is `1e-9 * norm(b)` for double-precision inputs. For single precision, the relative tolerance is `8 * eps('single')`. A supplied or estimated noise budget can raise this tolerance. `info.residualNorm` is measured on the original `A` and `b`. `info.feasible` tells you whether the estimate meets the effective bound. If you have a reference signal, evaluate its reconstruction separately with `norm(x-x_true)/norm(x_true)` for nonzero `x_true`.

## Default and publication modes

The default `auto` mode is an engineering extension of CNO-SMM. It normalizes columns, tries support pursuit in measurement and conditioned coordinates, and refits coefficients in the measurement space. For matrices small enough for a dense economy SVD, it also searches with a particle swarm, power-mean reweighting, the projected weighted-L1 update (Eq. 14) and a thin-QR solve of the positive-weight quadratic KKT system (Eqs. 16–20). The search can stop early when independent support estimates agree. On large matrices the default uses measurement-space pursuit and keeps sparse inputs sparse. Among feasible candidates it prefers the fewest nonzeros. `info.method` identifies the winning candidate and `info.outerIterations` counts swarm rounds.

For a reproduction of the released experiment solver, select `legacy`. It uses the original KKT/PNN implementation, absolute residual tolerance of `1e-4`, five swarm members, stagnation parameter 10 and seed 1. The released driver used exponent range `[-1 -0.2]` and cooling range `[1.1 1.6]`. For the ranges stated in Section V-A of the paper, use the second call below.

```matlab
[x, info] = cno_smm(A, b, struct('mode','legacy'));
opts = struct('mode','legacy', 'exponentRange',[-1 0], 'decayRange',[1.1 1.4]);
[x, info] = cno_smm(A, b, opts);
```

Both modes accept `seed`, `numModels`, `stallIterations`, `exponentRange` and `decayRange`. Auto uses three swarm members, two stagnant rounds and seed 1. Calls preserve the caller's random stream. MATLAB and Octave can choose different supports or generate different draws for the same seed.

## Reproduce the comparisons

```matlab
examples = demo_cno_smm();             % Bundled inputs and archived coefficient vectors
original = demo_cno_smm(struct('mode','legacy'));  % Fresh publication-mode solves
trials = benchmark_cno_smm(true);      % Default and legacy on identical generated inputs
addpath('tests'); test_cno_smm();      % Numerical and file-interface regressions
```

The tables use GNU Octave 11.3.0 with one OpenBLAS thread. Recovery means relative signal error below `1e-3` (paper Eq. 35). The solver received only the measurements and sensing matrix.

**Bundled experiment inputs.** The following are fresh solves. The demo additionally prints the archived `x_reference`, stored separately from `x_true`. Here the nonzero count uses `abs(x) > 1e-6`.

| Sensing matrix | True nonzeros | Legacy nnz / residual / relative error | Auto nnz / residual / relative error |
| --- | ---: | --- | --- |
| 20 × 200, condition number 10⁵ (Tables II–III) | 40 | 11 / 9.00e-5 / 1.41 | 20 / 1.72e-16 / 1.37 |
| 50 × 300, condition number 10⁵ | 10 | 25 / 9.80e-5 / 0.309 | 10 / 8.62e-16 / 4.23e-15 |
| 100 × 300, condition number 3.55 | 10 | 10 / 2.01e-13 / 8.03e-16 | 10 / 2.29e-13 / 1.09e-15 |

The three bundled solves took about 654 seconds in legacy mode and 0.21 seconds in auto mode on the verification machine. The first input has 40 generating coefficients and only 20 measurements. Both methods find alternative signals that fit the observations. The different default tolerances also affect the support count. To compare at the legacy residual budget on that input, set `noiseBound = 1e-4`.

**Generated and external inputs.** Each generated family uses five fixed seeds, 36 measurements, 96 columns and six nonzeros. The external check uses the first test image of each digit from UCI Optical Recognition of Handwritten Digits. It measures the original 64 pixel counts with one fixed 52 × 64 Gaussian matrix. The digits are real images and their compressed measurements are simulated.

| Dataset | Legacy recovered | Auto recovered |
| --- | ---: | ---: |
| Gaussian matrices | 5/5 | 5/5 |
| Matrices with condition number 10⁵ | 5/5 | 5/5 |
| Correlated column pairs | 3/5 | 5/5 |
| UCI handwritten digits, ten images | 1/10 | 10/10 |

The regression suite also generates a 72 × 120 problem with four nonzeros and Gaussian measurement noise at 5% of the clean measurement norm. The estimated noise budget was 1.061 times the realized noise norm. Both the estimated and supplied budgets produced a relative signal error of 0.0240.

To reproduce the external check, download `optdigits.tes` from [UCI](https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tes) and pass its path to the example.

```matlab
addpath('examples');
digits = benchmark_digits('optdigits.tes', true);
```
