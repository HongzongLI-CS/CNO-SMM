# CNO-SMM

CNO-SMM estimates a sparse signal `x` from a sensing matrix `A` and noiseless measurements `b = A*x`. The MATLAB implementation combines power-mean reweighting, a projection neural network and a particle swarm. It accepts `A` and `b` as its only required inputs.

Hongzong Li, Jun Wang, Hangjun Che and Dapeng Oliver Wu, “Compressed Sensing via Sequential Majorization-Minimization and Collaborative Neurodynamic Optimization,” *IEEE Transactions on Neural Networks and Learning Systems*, vol. 37, no. 12, pp. 7340–7353, 2026. [Paper (DOI)](https://doi.org/10.1109/TNNLS.2026.3710065)

## Run the examples

From the repository root in MATLAB or GNU Octave, run

```matlab
results = demo_cno_smm();
```

The demo runs the solver on three stored inputs. For each one it prints the new estimate's metrics alongside those computed from the archived estimate. `results(i).x` contains the new signal estimate. The code uses built-in linear algebra functions. The full demo took about 11 minutes in the single-threaded GNU Octave 11.3.0 verification run.

To solve one problem or use your own real, double-precision matrix and measurement vector, call

```matlab
addpath('src');
d = load('data/problem_id_4.mat');
[x, info] = cno_smm(d.A, d.b);
norm(d.A*x - d.b)
```

## Datasets and metrics

Each `.mat` file contains `A` (measurements by signal dimension), `b` (measurement vector), `x_true` (generating signal) and `x_reference` (archived solver output). The demo uses the last two fields only for evaluation. All three datasets are original experiment inputs.

| File in `data/` | `size(A)` | True nonzeros | Experiment |
| --- | ---: | ---: | --- |
| `problem_id_4.mat` | 20 × 200 | 40 | First setting in Tables II and III. The archived estimate was stored to six decimal places. |
| `trial1_n300_m50_k10_ill_conditioned.mat` | 50 × 300 | 10 | First trial of the ill-conditioned recovery experiment. As in the table example, the singular values decrease from 1 to 10⁻⁵. |
| `trial1_n300_m100_k10.mat` | 100 × 300 | 10 | Additional well-conditioned control from the experiment archive, with condition number 3.55. |

The demo counts coefficients with `abs(x) > 1e-6`. The measurement residual is `norm(A*x - b)`. Equation (35) evaluates signal recovery using `norm(x - x_true) / norm(x_true) < 1e-3`. The first dataset illustrates the difference. Its archived estimate has 12 nonzeros and a measurement residual of `6.46e-5`, as reported in Tables II and III, while its relative signal error is `1.34`.

## Verification

The original experiment code and this release were run on the same three inputs with GNU Octave 11.3.0, one OpenBLAS thread and the default seed. The two implementations returned identical coefficient vectors for each input. The following values come from those fresh runs.

| Input | Recovered nonzeros | Measurement residual | Relative signal error | Recovered under Eq. (35)? |
| --- | ---: | ---: | ---: | :---: |
| Table setting, 20 × 200 | 11 | 9.00e-5 | 1.41 | No |
| Ill-conditioned trial, 50 × 300 | 25 | 9.80e-5 | 0.309 | No |
| Well-conditioned control, 100 × 300 | 10 | 2.01e-13 | 8.03e-16 | Yes |

## Solver settings

`src/cno_smm.m` packages the experiment function `power_l2_norm_w_n2`. The defaults follow the archived driver and solver. Each solve uses five swarm members, a stagnation parameter of 10 and random seed 1. It samples the initial exponent from `[-1, -0.2)` and the cooling multiplier from `[1.1, 1.6)`. The implementation uses an absolute measurement residual tolerance of `1e-4` in its support refit. `info` reports the final residual, feasibility at that tolerance, the exact nonzero count and the number of outer iterations.

Section V-A describes a wider initial exponent range and a narrower cooling range. To run with the ranges stated in the paper, use

```matlab
options = struct('exponentRange', [-1 0], 'decayRange', [1.1 1.4]);
[x, info] = cno_smm(d.A, d.b, options);
```

The seed, swarm size and stagnation setting can also be supplied as `seed`, `numModels` and `stallIterations`. The swarm and rank decisions use random draws and numerical linear algebra, so fresh runs across MATLAB and Octave can yield different supports. The archived vectors provide fixed references across environments.
