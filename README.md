# CNO-SMM

A MATLAB and GNU Octave library for recovering a sparse signal from real linear measurements `A*x = b`. The solver selects the support automatically and uses built-in linear algebra.

## Cite CNO-SMM

Hongzong Li, Jun Wang, Hangjun Che, and Dapeng Oliver Wu (2026). “Compressed Sensing via Sequential Majorization-Minimization and Collaborative Neurodynamic Optimization.” *IEEE Transactions on Neural Networks and Learning Systems*, **37**(12), 7340–7353. [DOI 10.1109/TNNLS.2026.3710065](https://doi.org/10.1109/TNNLS.2026.3710065).

```bibtex
@article{TNNLS-Li-Wang-Che-Wu2026,
  author  = {Li, Hongzong and Wang, Jun and Che, Hangjun and Wu, Dapeng Oliver},
  title   = {Compressed Sensing via Sequential Majorization-Minimization and Collaborative Neurodynamic Optimization},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  year    = {2026},
  month   = dec,
  volume  = {37},
  number  = {12},
  pages   = {7340--7353},
  doi     = {10.1109/TNNLS.2026.3710065}
}
```

## Quick start

From the repository root, add the solver to your path and pass your matrix and measurements.

```matlab
addpath('src');
[x, info] = cno_smm(A, b);
```

For an `m`-by-`n` sensing matrix, `b` contains `m` measurements and `x` contains `n` coefficients. Dense and sparse matrices are supported. `info.sparsity` counts nonzero coefficients, `info.residualNorm` reports the measurement residual in the original units, and `info.feasible` indicates whether it meets `info.residualTolerance`.

Run `[x, info] = demo_cno_smm();` to try the solver with bundled data. To use the library from another project, add the repository root and its `src` directory to your path.

## MAT files and batches

```matlab
[X, info] = recover_dataset('my_data.mat');
```

Store the sensing matrix as `A` and the measurements as `b`. For multiple signals measured with the same matrix, put one measurement vector in each column of `b`. Each column `X(:,j)` and its diagnostics `info(j)` correspond to that signal.

## Noisy measurements

The default assumes noiseless measurements. If a bound on the measurement error is known, pass its Euclidean norm in the units of `b`. For unknown noise levels, `'estimate'` uses held-out measurement rows and assumes independent sensor noise of similar variance. Estimation requires at least eight rows for a nonzero sensing problem.

```matlab
options = struct('noiseBound', 'estimate');   % or a numeric bound, e.g. 0.02
[x, info] = cno_smm(A, b, options);
```

`recover_dataset` accepts the same options as its second argument. Use `help cno_smm` for the full solver interface.

## Tests

```matlab
addpath('tests');
test_cno_smm();
```
