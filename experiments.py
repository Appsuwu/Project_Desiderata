"""Run the Section 6 benchmarks and write tables and convergence figures."""

import argparse
import csv
import platform
import sys
import warnings
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.utils import optimize
from threadpoolctl import threadpool_limits

from binary import BinaryModel
from main import one_hot, prepare
from multi import MulticlassSoftmax
from newt import newton_cg


SEED = 0
TOL = 1e-6
SKLEARN_VERSION = "1.2.2"
SKLEARN_LIMITS = {"saga": 6000, "newton-cg": 150, "lbfgs": 2000}
METHODS = {
    "own-newton-cg": ("Own Newton–CG", "#165a9f", "o"),
    "saga": ("sklearn SAGA", "#d06728", "^"),
    "newton-cg": ("sklearn Newton–CG", "#238675", "s"),
    "lbfgs": ("sklearn L-BFGS", "#8756a2", "D"),
}


def datasets():
    X, y = load_digits(return_X_y=True)
    mask = y <= 1
    return [
        ("Digits 0 vs 1", X[mask], y[mask]),
        ("Breast Cancer", *load_breast_cancer(return_X_y=True)),
        ("Digits 10 classes", X, y),
        ("Wine", *load_wine(return_X_y=True)),
    ]


def fit_sklearn(solver, X, y, lam, max_iter):
    # Binary OvR uses one sigmoid. Multiclass auto uses multinomial loss.
    model = LogisticRegression(
        solver=solver, C=1 / lam, tol=TOL, max_iter=max_iter,
        random_state=SEED, fit_intercept=True,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = perf_counter()
        model.fit(X[:, :-1], y)
        seconds = perf_counter() - start
    convergence = [str(item.message) for item in caught
                   if issubclass(item.category, ConvergenceWarning)
                   or "line search" in str(item.message).lower()]
    parameters = np.vstack([model.coef_.T, model.intercept_])
    if parameters.shape[1] == 1:
        parameters = parameters[:, 0]
    return parameters, int(model.n_iter_[0]), seconds, " | ".join(convergence)


def newton_counts(X, y, lam, max_iter):
    # scikit-learn 1.2.2 has no public CG counters. Observe its original _cg
    # implementation during a separate, untimed fit. i counts completed updates.
    original_cg = optimize._cg
    counts = {"cg": 0, "hvp": 0}

    def counted_cg(hvp, *args, **kwargs):
        def counted_hvp(v):
            counts["hvp"] += 1
            return hvp(v)

        return original_cg(counted_hvp, *args, **kwargs)

    def observe_return(frame, event, arg):
        if event == "return" and frame.f_code is original_cg.__code__:
            counts["cg"] += frame.f_locals["i"]

    previous_profile = sys.getprofile()
    with patch.object(optimize, "_cg", counted_cg):
        sys.setprofile(observe_return)
        try:
            parameters, iterations, _, _ = fit_sklearn(
                "newton-cg", X, y, lam, max_iter)
        finally:
            sys.setprofile(previous_profile)
    if iterations and counts["hvp"] == 0:
        raise RuntimeError("The scikit-learn Newton–CG counter did not attach.")
    return counts, parameters, iterations


def measure(model, theta, X_test, y_test):
    objective = model.objective(theta)
    grad_norm = float(np.linalg.norm(model.gradient(theta)))
    if theta.ndim == 1:
        p = model.activation(X_test @ theta)
        probabilities = np.column_stack((1 - p, p))
        brier = float(np.mean((p - y_test) ** 2))
    else:
        probabilities = model.softmax_rows(X_test @ theta)
        brier = None
    return {
        "train_objective": objective,
        "final_grad_l2": grad_norm,
        "test_log_loss": log_loss(y_test, probabilities,
                                  labels=np.arange(probabilities.shape[1])),
        "test_accuracy": float(np.mean(probabilities.argmax(axis=1) == y_test)),
        "test_brier_binary": brier,
    }


def run_own(label, model, theta0, X_test, y_test, repeats, method):
    runs = [newton_cg(model, theta0) for _ in range(repeats)]
    theta, info = runs[0]
    if any(other["status"] != info["status"] or not np.allclose(w, theta)
           for w, other in runs):
        raise RuntimeError(f"Inconsistent repeats for {label}, {method}")
    row = {
        "task": label, "method": method,
        "median_fit_ms": 1000 * median(run["time"] for _, run in runs),
        "iterations": info["outer_iters"], "cg_iterations": info["total_cg_iters"],
        "hvp_calls": info["n_hvp"], "objective_calls": info["n_obj"],
        "gradient_calls": info["n_grad"], "status": info["status"],
        **measure(model, theta, X_test, y_test),
    }
    times = np.median([run["history"]["time"] for _, run in runs], axis=0)
    curve = [
        {"task": label, "method": method, "iteration": i, "hvp_calls": hvp,
         "median_fit_ms": t * 1000, "train_objective": value}
        for i, (hvp, t, value) in enumerate(
            zip(info["history"]["hvp"], times, info["history"]["objective"]))
    ]
    return row, curve, [run["time"] for _, run in runs]


def benchmark_sklearn(label, solver, model, theta0, X, y, X_test, y_test, lam, repeats):
    print(f"  {solver}", flush=True)
    limit = SKLEARN_LIMITS[solver]
    runs = [fit_sklearn(solver, X, y, lam, limit) for _ in range(repeats)]
    theta, iterations, _, warning = runs[0]
    if any(k != iterations or not np.allclose(w, theta) for w, k, _, _ in runs):
        raise RuntimeError(f"Inconsistent repeats for {label}, {solver}")

    budgets = set(range(1, min(iterations, 15)))
    if iterations > 15:
        budgets.update(np.geomspace(15, iterations, 16).astype(int))
    budgets.discard(iterations)
    curve = [{"task": label, "method": solver, "iteration": 0,
              "hvp_calls": 0, "median_fit_ms": 0,
              "train_objective": model.objective(theta0)}]
    for budget in sorted(budgets | {iterations}):
        samples = (runs if budget == iterations else
                   [fit_sklearn(solver, X, y, lam, budget) for _ in range(repeats)])
        w, observed_steps, _, _ = samples[0]
        counts = {"cg": None, "hvp": None}
        if solver == "newton-cg":
            counts, traced_w, traced_steps = newton_counts(
                X, y, lam, limit if budget == iterations else budget)
            if traced_steps != observed_steps or not np.allclose(traced_w, w):
                raise RuntimeError(f"Newton–CG instrumentation changed the fit on {label}")
        elapsed_ms = 1000 * median(sample[2] for sample in samples)
        curve.append({"task": label, "method": solver, "iteration": observed_steps,
                      "hvp_calls": counts["hvp"] or 0, "median_fit_ms": elapsed_ms,
                      "train_objective": model.objective(w)})
    row = {
        "task": label, "method": solver, "median_fit_ms": elapsed_ms,
        "iterations": iterations, "cg_iterations": counts["cg"],
        "hvp_calls": counts["hvp"] or 0, "objective_calls": None,
        "gradient_calls": None, "status": warning or "converged",
        **measure(model, theta, X_test, y_test),
    }
    return row, curve, [sample[2] for sample in runs]


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def convergence_plots(output, task_names, curves):
    axes_settings = {
        "iteration": ("Iterations / SAGA epochs", 10),
        "hvp_calls": ("Cumulative Hessian–vector products", 10),
        "median_fit_ms": ("Median elapsed fit time (ms)", 1),
    }
    for x_key, (label, threshold) in axes_settings.items():
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.7))
        selected = ("own-newton-cg", "newton-cg") if x_key == "hvp_calls" else METHODS
        for ax, task in zip(axes.flat, task_names):
            task_curves = [point for point in curves if point["task"] == task]
            best = min(point["train_objective"] for point in task_curves)
            for method in selected:
                name, color, marker = METHODS[method]
                series = [point for point in task_curves if point["method"] == method]
                gap = [max(point["train_objective"] - best, 1e-12) for point in series]
                ax.plot([point[x_key] for point in series], gap, label=name,
                        linewidth=1.6, color=color, marker=marker, markersize=3)
            ax.set_title(task, loc="left", fontweight="bold")
            ax.set(xlabel=label, ylabel="Training objective gap")
            ax.set_xscale("symlog", linthresh=threshold)
            ax.set_yscale("log")
            ax.grid(True, which="major", alpha=0.22)
            ax.spines[["top", "right"]].set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.933),
                   ncol=len(selected), frameon=False)
        fig.suptitle(f"Solver convergence by {label.lower()}", fontsize=16, fontweight="bold")
        fig.tight_layout(rect=(0.025, 0.025, 0.975, 0.89))
        fig.savefig(output / f"convergence_{x_key}.png", dpi=170)
        plt.close(fig)


def markdown_table(headers, rows):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *["| " + " | ".join(map(str, row)) + " |" for row in rows],
    ])


def write_report(output, rows, task_rows, lam, repeats):
    def format_cells(row):
        return [
            row["task"], METHODS.get(row["method"], ("Own Newton–CG (atan)",))[0],
            f'{row["train_objective"]:.6f}', f'{row["final_grad_l2"]:.2e}',
            f'{row["test_log_loss"]:.5f}', f'{row["test_accuracy"]:.2%}',
            f'{row["median_fit_ms"]:.2f}', row["iterations"],
            row["cg_iterations"] if row["cg_iterations"] is not None else "—",
            row["hvp_calls"],
        ]

    standard = [row for row in rows if row["method"] in METHODS]
    calibration = [
        [row["task"], "atan" if row["method"] == "own-atan" else "sigmoid",
         f'{row["test_accuracy"]:.2%}', f'{row["test_log_loss"]:.5f}',
         f'{row["test_brier_binary"]:.5f}', row["hvp_calls"]]
        for row in rows if row["method"] in ("own-newton-cg", "own-atan")
        and row["test_brier_binary"] is not None
    ]
    warnings_observed = [
        f'- **{row["task"]}, {row["method"]}.** {row["status"].replace(chr(10), " ")}'
        for row in rows if row["status"] != "converged"
    ]
    content = [
        "# Section 6 · Solver comparisons",
        "## Experimental setup",
        f"We used a stratified 75/25 split (seed {SEED}) for each task. We standardized using "
        "training means and standard deviations, set the scale of constant columns to one, and "
        "appended a bias column for the project solver. scikit-learn fit its own unpenalized intercept "
        "on the same standardized features. The three source datasets yield four tasks.",
        markdown_table(
            ["Task", "Features + bias", "Training counts by label", "Test counts by label"],
            [[r["task"], r["features_with_bias"], r["train_counts"], r["test_counts"]]
             for r in task_rows]),
        f"Every standard fit targets the same summed loss plus λ/2 times the squared norm of "
        f"the non-bias weights. In scikit-learn 1.2.2, multiplying its L2 objective by C yields "
        f"the summed loss with penalty 1/(2C). We therefore use C = 1/λ = {1/lam:g} "
        f"for λ = {lam:g}. The binary sklearn model uses one sigmoid and the multiclass model "
        "uses multinomial softmax. The same project objective and Euclidean/Frobenius gradient norm "
        "are evaluated on every solver's fitted parameters.",
        f"Times are medians of {repeats} fresh fits on the same split and seed, with one numerical "
        f"thread. They exclude preprocessing and external diagnostics. Python {platform.python_version()}, "
        f"NumPy {np.__version__}, SciPy {scipy.__version__}, scikit-learn {sklearn.__version__}, "
        f"{platform.system()} {platform.machine()}. The tolerance argument is {TOL:g} across "
        "solvers, which apply their own stopping rules. SAGA iterations are epochs.",
        "## Standard models",
        markdown_table(["Task", "Solver", "Train objective", "Final gradient L2", "Test log loss",
                        "Test accuracy", "Median ms", "Iterations", "CG updates", "HVP calls"],
                       [format_cells(row) for row in standard]),
        "CG updates and HVP calls for sklearn Newton–CG were counted in separate untimed fits "
        "using its version-pinned internal CG routine. SAGA and L-BFGS use zero HVPs. "
        "A dash means the method has no inner CG loop. For iteration and time curves, sklearn "
        "checkpoints are cold restarts with identical seeds and increasing iteration caps. "
        "The wall-clock curves compare each capped fit's median, including solver setup. The "
        "project solver exposes its native history. The plotted gap is relative to the best "
        "standard objective observed on that task, floored at 10⁻¹² for the log axis.",
        "## Binary sigmoid and arctan",
        markdown_table(["Task", "Activation", "Test accuracy", "Test log loss", "Test Brier", "HVP calls"],
                       calibration),
        "Lower Brier score and log loss mean better probabilistic predictions on this split. "
        "The binary arctan objective uses the primitive anchored at zero. Its raw objective "
        "has a different scale and is excluded from the standard objective-gap plots. "
        "Its derivative decays polynomially at extreme scores, whereas sigmoid curvature "
        "decays exponentially. That changes the Hessian weights and can change Newton and "
        "CG work, so compare the HVP counts alongside the probability scores. "
        "The experiment covers binary arctan and standard multiclass softmax.",
    ]
    content.append("## Reading the results")
    for task_row in task_rows:
        task = task_row["task"]
        comparisons = [row for row in standard if row["task"] == task]
        objectives = [row["train_objective"] for row in comparisons]
        fastest = min(comparisons, key=lambda row: row["median_fit_ms"])
        content.append(
            f'**{task}.** The spread in the four final training objectives was '
            f'{max(objectives) - min(objectives):.3g}. On this machine, '
            f'{METHODS[fastest["method"]][0]} had the lowest median fit time '
            f'({fastest["median_fit_ms"]:.2f} ms).'
        )
    for task in (row["task"] for row in rows if row["method"] == "own-atan"):
        sigmoid, atan = [row for row in rows if row["task"] == task
                         and row["method"] in ("own-newton-cg", "own-atan")]
        content.append(
            f'**{task}.** Sigmoid and arctan test accuracy were '
            f'{sigmoid["test_accuracy"]:.2%} and {atan["test_accuracy"]:.2%}. '
            f'Test Brier scores were {sigmoid["test_brier_binary"]:.5f} and '
            f'{atan["test_brier_binary"]:.5f}, and HVP counts were '
            f'{sigmoid["hvp_calls"]} and {atan["hvp_calls"]}, respectively. '
            'These results reflect one held-out split.'
        )
    if warnings_observed:
        content.extend(["## Solver warnings", "\n".join(warnings_observed)])
    content.extend([
        "## Convergence",
        "![Convergence by iterations](convergence_iteration.png)",
        "![Convergence by Hessian–vector products](convergence_hvp_calls.png)",
        "![Convergence by elapsed time](convergence_median_fit_ms.png)",
    ])
    (output / "section6_report.md").write_text("\n\n".join(content) + "\n", encoding="utf-8")


def run(output, lam, repeats):
    rows, curves, task_rows, timings = [], [], [], []
    for label, features, classes in datasets():
        print(f"Benchmarking {label}", flush=True)
        X, X_test, y, y_test = prepare(features, classes, seed=SEED)
        n_classes = len(np.unique(classes))
        task_rows.append({
            "task": label, "features_without_bias": X.shape[1] - 1,
            "features_with_bias": X.shape[1],
            "train_counts": ", ".join(map(str, np.bincount(y, minlength=n_classes))),
            "test_counts": ", ".join(map(str, np.bincount(y_test, minlength=n_classes))),
        })
        if n_classes == 2:
            model = BinaryModel(X, y, lam)
            theta0 = np.zeros(X.shape[1])
        else:
            model = MulticlassSoftmax(X, one_hot(y, n_classes), lam)
            theta0 = np.zeros((X.shape[1], n_classes))
        benchmarks = [run_own(label, model, theta0, X_test, y_test, repeats, "own-newton-cg")]
        benchmarks.extend(
            benchmark_sklearn(label, solver, model, theta0, X, y, X_test, y_test, lam, repeats)
            for solver in SKLEARN_LIMITS
        )
        if n_classes == 2:
            atan = BinaryModel(X, y, lam, activation="atan")
            benchmarks.append(run_own(label, atan, theta0, X_test, y_test, repeats, "own-atan"))
        for row, curve, samples in benchmarks:
            rows.append(row)
            if row["method"] != "own-atan":
                curves.extend(curve)
            timings.extend({"task": label, "method": row["method"], "repeat": i,
                            "fit_ms": time * 1000} for i, time in enumerate(samples, 1))
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "metrics.csv", rows)
    save_csv(output / "dataset_counts.csv", task_rows)
    save_csv(output / "convergence.csv", curves)
    save_csv(output / "timing_runs.csv", timings)
    convergence_plots(output, [row["task"] for row in task_rows], curves)
    write_report(output, rows, task_rows, lam, repeats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("section6-results"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--lam", type=float, default=1.0)
    args = parser.parse_args()
    if args.repeats < 3 or not np.isfinite(args.lam) or args.lam <= 0:
        parser.error("Use --repeats >= 3 and a finite --lam > 0.")
    if sklearn.__version__ != SKLEARN_VERSION:
        parser.error(f"Use scikit-learn {SKLEARN_VERSION} for verified CG/HVP counters.")
    with threadpool_limits(limits=1):
        run(args.output, args.lam, args.repeats)
