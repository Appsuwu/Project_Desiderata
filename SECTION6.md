# Section 6 experiments

Run the benchmark from the repository root.

    conda env create -f environment.yml
    conda activate desiderata
    python main.py --output section6-results

The default is five fresh fits per task and solver with a fixed split and one
numerical thread. Use `--repeats` (at least three) and `--lam` to change the
configuration. Runtime depends mainly on the SAGA checkpoints for 10-class Digits.

The command generates four CSV files and three PNG figures. The checked-in
[results](section6-results/) include final metrics, class counts, individual
timing samples, and convergence checkpoints. Use a separate `--output` directory
to keep the checked-in results when running the benchmark again.

The scikit-learn version is pinned because the Newton--CG work counters observe
its internal CG routine in a separate, untimed fit. Timed fits use the
unmodified scikit-learn estimator.

The experimental write-up is in `Experiment_Report.tex` in
[Overleaf](https://www.overleaf.com/project/6b16ed993c5e02cfeb83f64a).
The original [Markdown write-up](https://github.com/Appsuwu/Project_Desiderata/blob/82ce864774ef92037703b36849eb2e9443316f56/section6-results/section6_report.md)
is available in the repository history.
