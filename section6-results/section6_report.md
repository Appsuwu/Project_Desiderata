# Section 6 · Solver comparisons

## Experimental setup

We used a stratified 75/25 split (seed 0) for each task. We standardized using training means and standard deviations, set the scale of constant columns to one, and appended a bias column for the project solver. scikit-learn fit its own unpenalized intercept on the same standardized features. The three source datasets yield four tasks.

| Task | Features + bias | Training counts by label | Test counts by label |
| --- | --- | --- | --- |
| Digits 0 vs 1 | 65 | 133, 137 | 45, 45 |
| Breast Cancer | 31 | 159, 267 | 53, 90 |
| Digits 10 classes | 65 | 133, 136, 133, 137, 136, 136, 136, 134, 131, 135 | 45, 46, 44, 46, 45, 46, 45, 45, 43, 45 |
| Wine | 14 | 44, 53, 36 | 15, 18, 12 |

Every standard fit targets the same summed loss plus λ/2 times the squared norm of the non-bias weights. In scikit-learn 1.2.2, multiplying its L2 objective by C yields the summed loss with penalty 1/(2C). We therefore use C = 1/λ = 1 for λ = 1. The binary sklearn model uses one sigmoid and the multiclass model uses multinomial softmax. The same project objective and Euclidean/Frobenius gradient norm are evaluated on every solver's fitted parameters.

Times are medians of 5 fresh fits on the same split and seed, with one numerical thread. They exclude preprocessing and external diagnostics. Python 3.11.7, NumPy 1.26.4, SciPy 1.11.4, scikit-learn 1.2.2, Windows AMD64. The tolerance argument is 1e-06 across solvers, which apply their own stopping rules. SAGA iterations are epochs.

## Standard models

| Task | Solver | Train objective | Final gradient L2 | Test log loss | Test accuracy | Median ms | Iterations | CG updates | HVP calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Digits 0 vs 1 | Own Newton–CG | 3.026636 | 8.72e-10 | 0.00458 | 100.00% | 2.09 | 12 | 40 | 40 |
| Digits 0 vs 1 | sklearn SAGA | 3.026636 | 6.18e-04 | 0.00458 | 100.00% | 132.95 | 1174 | — | 0 |
| Digits 0 vs 1 | sklearn Newton–CG | 3.026636 | 7.20e-07 | 0.00458 | 100.00% | 4.18 | 13 | 32 | 32 |
| Digits 0 vs 1 | sklearn L-BFGS | 3.026636 | 1.11e-04 | 0.00458 | 100.00% | 2.56 | 21 | — | 0 |
| Breast Cancer | Own Newton–CG | 27.059159 | 8.87e-09 | 0.08587 | 95.80% | 2.66 | 13 | 57 | 57 |
| Breast Cancer | sklearn SAGA | 27.059159 | 5.14e-04 | 0.08587 | 95.80% | 126.65 | 1358 | — | 0 |
| Breast Cancer | sklearn Newton–CG | 27.059159 | 9.10e-07 | 0.08587 | 95.80% | 4.80 | 14 | 53 | 53 |
| Breast Cancer | sklearn L-BFGS | 27.059159 | 5.40e-04 | 0.08587 | 95.80% | 3.17 | 31 | — | 0 |
| Digits 10 classes | Own Newton–CG | 93.847088 | 4.23e-07 | 0.11433 | 97.11% | 84.56 | 15 | 162 | 162 |
| Digits 10 classes | sklearn SAGA | 93.850816 | 5.98e-02 | 0.11416 | 97.11% | 19429.19 | 6000 | — | 0 |
| Digits 10 classes | sklearn Newton–CG | 93.847088 | 9.98e-07 | 0.11433 | 97.11% | 86.95 | 18 | 167 | 167 |
| Digits 10 classes | sklearn L-BFGS | 93.847089 | 1.04e-02 | 0.11433 | 97.11% | 49.37 | 88 | — | 0 |
| Wine | Own Newton–CG | 11.168641 | 3.16e-07 | 0.03291 | 100.00% | 3.30 | 11 | 47 | 47 |
| Wine | sklearn SAGA | 11.168641 | 1.61e-04 | 0.03291 | 100.00% | 10.27 | 312 | — | 0 |
| Wine | sklearn Newton–CG | 11.168641 | 1.16e-06 | 0.03291 | 100.00% | 4.50 | 12 | 44 | 44 |
| Wine | sklearn L-BFGS | 11.168641 | 3.58e-04 | 0.03291 | 100.00% | 4.38 | 25 | — | 0 |

CG updates and HVP calls for sklearn Newton–CG were counted in separate untimed fits using its version-pinned internal CG routine. SAGA and L-BFGS use zero HVPs. A dash means the method has no inner CG loop. For iteration and time curves, sklearn checkpoints are cold restarts with identical seeds and increasing iteration caps. The wall-clock curves compare each capped fit's median, including solver setup. The project solver exposes its native history. The plotted gap is relative to the best standard objective observed on that task, floored at 10⁻¹² for the log axis.

## Binary sigmoid and arctan

| Task | Activation | Test accuracy | Test log loss | Test Brier | HVP calls |
| --- | --- | --- | --- | --- | --- |
| Digits 0 vs 1 | sigmoid | 100.00% | 0.00458 | 0.00031 | 40 |
| Digits 0 vs 1 | atan | 100.00% | 0.01083 | 0.00017 | 27 |
| Breast Cancer | sigmoid | 95.80% | 0.08587 | 0.02677 | 57 |
| Breast Cancer | atan | 95.80% | 0.12565 | 0.03547 | 44 |

Lower Brier score and log loss mean better probabilistic predictions on this split. The binary arctan objective uses the primitive anchored at zero. Its raw objective has a different scale and is excluded from the standard objective-gap plots. Its derivative decays polynomially at extreme scores, whereas sigmoid curvature decays exponentially. That changes the Hessian weights and can change Newton and CG work, so compare the HVP counts alongside the probability scores. The experiment covers binary arctan and standard multiclass softmax.

## Reading the results

**Digits 0 vs 1.** The spread in the four final training objectives was 3.73e-07. On this machine, Own Newton–CG had the lowest median fit time (2.09 ms).

**Breast Cancer.** The spread in the four final training objectives was 1.2e-07. On this machine, Own Newton–CG had the lowest median fit time (2.66 ms).

**Digits 10 classes.** The spread in the four final training objectives was 0.00373. On this machine, sklearn L-BFGS had the lowest median fit time (49.37 ms).

**Wine.** The spread in the four final training objectives was 2.85e-08. On this machine, Own Newton–CG had the lowest median fit time (3.30 ms).

**Digits 0 vs 1.** Sigmoid and arctan test accuracy were 100.00% and 100.00%. Test Brier scores were 0.00031 and 0.00017, and HVP counts were 40 and 27, respectively. These results reflect one held-out split.

**Breast Cancer.** Sigmoid and arctan test accuracy were 95.80% and 95.80%. Test Brier scores were 0.02677 and 0.03547, and HVP counts were 57 and 44, respectively. These results reflect one held-out split.

## Solver warnings

- **Digits 10 classes, saga.** The max_iter was reached which means the coef_ did not converge

## Convergence

![Convergence by iterations](convergence_iteration.png)

![Convergence by Hessian–vector products](convergence_hvp_calls.png)

![Convergence by elapsed time](convergence_median_fit_ms.png)
