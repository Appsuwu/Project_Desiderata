# Section 6 experiments

This branch starts at atandra-work (ec57192).

[Read the results and convergence plots](section6-results/section6_report.md).

Run the benchmark from the repository root:

    conda env create -f environment.yml
    conda activate desiderata
    python experiments.py --output section6-results

The default is five fresh fits per task and solver with a fixed split and one
numerical thread. Use --repeats (at least three) and --lam to change the
configuration. Runtime depends mainly on the SAGA checkpoints for 10-class Digits.

The output folder contains a Markdown write-up, dataset counts, final metrics,
individual timing samples, convergence checkpoints, and three PNG figures.
The scikit-learn version is pinned because the Newton-CG work counters observe
its internal CG implementation in an untimed fit. The timed fits use the
unmodified sklearn estimator.
