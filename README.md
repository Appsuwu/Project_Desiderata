# Project Desiderata - CCBS
Class: COT5615 Math for Intelligent Systems
Project: Convex Classification Beyond Softmax
Group: The Incident
Members:
    Evangline Liu
    Atandra Mahalder
    Ritik Raj
    David Zamora

## Running instructions

Run the benchmark from the repository root.

    conda env create -f environment.yml
    conda activate desiderata
    python main.py --output section6-results-rerun
   
If Miniconda or Anaconda not installed

    IN CASE OF VERSION ISSUES
    (installing compatable version of python)

    py -3.10 -m venv .venv
    .\.venv\Scripts\Activate.ps1

    (use the installs if something is missing)
    python -m pip install numpy==1.24.4
    python -m pip install scikit-learn==1.2.2
    python -m pip install matplotlib

    python main.py --output section6-results-rerun

The default is five fresh fits per task and solver with a fixed split and one
numerical thread. Use `--repeats` (at least three) and `--lam` to change the
configuration. Runtime depends mainly on the SAGA checkpoints for 10-class Digits.

The command generates four CSV files and four PNG figures. The
[Windows run](section6-results/) supplies the standard solver comparison in
the report. The [macOS run](section6-results-macos/) includes the arctan
checkpoints and convergence plot used in Figure 4. The command above writes
fresh results to `section6-results-rerun/`.

The scikit-learn version is pinned because the Newton--CG work counters observe
its internal CG routine in a separate, untimed fit. Timed fits use the
unmodified scikit-learn estimator.

The experimental write-up is in `Experiment_Report.tex` in
[Overleaf](https://www.overleaf.com/project/6b16ed993c5e02cfeb83f64a).
The original [Markdown write-up](https://github.com/Appsuwu/Project_Desiderata/blob/82ce864774ef92037703b36849eb2e9443316f56/section6-results/section6_report.md)
is available in the repository history.