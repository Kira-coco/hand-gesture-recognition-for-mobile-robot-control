"""Generate reproducible tables and scientific plots from actual comparison results."""

from __future__ import annotations

import csv
from collections import Counter
import os
from pathlib import Path
import textwrap


PROTOCOLS = ("A_random", "B_subject")
METHODS = ("landmarks", "hog")
PLOT_PROTOCOLS = {"A_random": "A / random images", "B_subject": "B / unseen users"}
PLOT_METHODS = {"landmarks": "Landmarks + SVM", "hog": "HOG + SVM"}
PROTOCOL_NAMES = PLOT_PROTOCOLS
METHOD_NAMES = PLOT_METHODS
COMMAND_LABELS = ["FORWARD", "LEFT", "RIGHT", "STOP", "NO\nCOMMAND"]
COMMAND_ORDER = ["FORWARD", "LEFT", "RIGHT", "STOP", "NO_COMMAND"]


def _number(value: object, default: float = 0.0) -> float:
    return default if value is None else float(value)


def _percent(value: object) -> str:
    return f"{100 * _number(value):.2f}%"


def _ordered_experiments(summary: dict) -> list[dict]:
    lookup = {(item["protocol"], item["method"]): item for item in summary["experiments"]}
    if len(lookup) != 4 or set(lookup) != {(p, m) for p in PROTOCOLS for m in METHODS}:
        raise ValueError("Reporting requires exactly two methods under each of the two protocols")
    return [lookup[(protocol, method)] for protocol in PROTOCOLS for method in METHODS]


def _flat_row(experiment: dict, summary: dict) -> dict:
    protocol, method = experiment["protocol"], experiment["method"]
    counts = summary["protocols"][protocol]["counts"]
    test, baseline = experiment["test"], experiment["baseline_test"]
    latency = experiment["cpu_latency"]
    result = {
        "protocol": protocol,
        "method": method,
        "selected_images": summary["selection"]["images"],
        "seed": summary["selection"]["seed"],
    }
    for split in ("train", "val", "test"):
        result[f"{split}_images"] = counts[split]["images"]
        result[f"{split}_users"] = counts[split]["users"]
    for name in ("accuracy", "macro_f1", "false_movement_rate", "false_command_rate",
                 "missed_command_rate", "command_recall", "coverage", "no_command_images",
                 "false_movement_count", "false_command_count", "stop_to_movement_count"):
        result[name] = test.get(name)
    for name in ("accuracy", "false_movement_rate", "false_command_rate", "missed_command_rate"):
        result[f"baseline_{name}"] = baseline.get(name)
    for name in ("mean_ms", "median_ms", "p95_ms", "images"):
        result[f"cpu_{name}"] = latency.get(name)
    for name in ("movement", "stop", "margin"):
        result[f"threshold_{name}"] = experiment["thresholds"].get(name)
    result["model_path"] = experiment["model_path"]
    return result


def _table(experiments: list[dict]) -> list[str]:
    lines = [
        "| Protocol | Method | Accuracy | Macro F1 | False movement | False command incl. STOP | Missed command | CPU mean / P95 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in experiments:
        metrics, cpu = item["test"], item["cpu_latency"]
        lines.append(
            f"| {PROTOCOL_NAMES[item['protocol']]} | {METHOD_NAMES[item['method']]} "
            f"| {_percent(metrics['accuracy'])} | {_number(metrics['macro_f1']):.4f} "
            f"| {_percent(metrics['false_movement_rate'])} | {_percent(metrics['false_command_rate'])} "
            f"| {_percent(metrics['missed_command_rate'])} "
            f"| {_number(cpu['mean_ms']):.2f} / {_number(cpu['p95_ms']):.2f} ms |"
        )
    return lines


def _generalization_text(experiments: list[dict]) -> list[str]:
    lookup = {(item["protocol"], item["method"]): item for item in experiments}
    lines = []
    for method in METHODS:
        a, b = lookup[("A_random", method)], lookup[("B_subject", method)]
        baseline = [item["baseline_test"]["accuracy"] for item in (a, b)]
        final = [item["test"]["accuracy"] for item in (a, b)]
        thresholds = [item["thresholds"]["movement"] for item in (a, b)]
        lines.append(
            f"- **{METHOD_NAMES[method]}**. Baseline accuracy was {_percent(baseline[0])} in A "
            f"and {_percent(baseline[1])} in B. Final accuracy was {_percent(final[0])} in A "
            f"and {_percent(final[1])} in B. The validation-selected movement thresholds were "
            f"{thresholds[0]:.2f} and {thresholds[1]:.2f}, respectively."
        )
        if (baseline[0] - baseline[1]) * (final[0] - final[1]) < 0:
            lines.append(
                "  The ordering changes after rejection, so the final difference reflects "
                "the rejection policies as well as the different data splits."
            )
    return lines


def _cpu_text(summary: dict) -> list[str]:
    cpu = summary.get("cpu", {})
    versions = ", ".join(f"{name} {value}" for name, value in cpu.get("package_versions", {}).items())
    return [
        f"- Processor: {cpu.get('processor') or 'Unrecorded'}",
        f"- Logical CPUs: {cpu.get('logical_cpus', 'Unrecorded')}",
        f"- Platform: {cpu.get('platform', 'Unrecorded')}",
        f"- Python: {cpu.get('python', 'Unrecorded')}",
        f"- Benchmark dependencies: {versions or 'See comparison.json'}",
        "",
        "Each model was warmed up with three training photos. Timing covers disk reads, decoding, "
        "localization, feature extraction, classification and rejection. Initialization and warm-up "
        "are excluded. The benchmark does not reuse extracted features. OS file caching may affect latency.",
    ]


def _failure_reason_table(root: Path, experiments: list[dict]) -> list[str]:
    shown = ("no_hand", "ambiguous_hands", "non_command_gesture", "low_confidence", "accepted")
    lines = [
        "## Error causes",
        "",
        "Counts include rows where the final output differs from the true command.",
        "",
        "| Protocol / method | Errors | No hand | Ambiguous hands | Predicted NO_COMMAND | Low confidence | Wrong accepted command | Other |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    other_details = []
    for item in experiments:
        path = root / Path(item["predictions_path"])
        with path.open(encoding="utf-8-sig", newline="") as stream:
            errors = [row for row in csv.DictReader(stream) if row["true_command"] != row["command"]]
        counts = Counter(row.get("reason", "unknown") for row in errors)
        others = {key: count for key, count in sorted(counts.items()) if key not in shown}
        label = f"{PROTOCOL_NAMES[item['protocol']]} / {METHOD_NAMES[item['method']]}"
        cells = [len(errors), *(counts[key] for key in shown), sum(others.values())]
        lines.append(f"| {label} | {' | '.join(str(value) for value in cells)} |")
        if others:
            details = ", ".join(f"`{key}` ({count})" for key, count in others.items())
            other_details.append(f"- Other causes for {label}: {details}.")
    return [*lines, "", *other_details, ""]


def _markdown_report(root: Path, summary: dict, experiments: list[dict]) -> str:
    selection = summary["selection"]
    lines = [
        "# Gesture recognition benchmark",
        "",
        f"Both methods and protocols use the same {selection['images']:,}-image HaGRID pool "
        f"with random seed {selection['seed']}.",
        "",
        "## Methods and splits",
        "",
        "MediaPipe locates the hand in each complete image. The two methods represent the detected hand "
        "using either normalized landmark geometry or image gradients (HOG). Both use RBF SVMs with "
        "C = 8 and three-fold sigmoid calibration fitted within training. B groups calibration folds "
        "by user. Each rejection policy is selected on its own validation set. Test metrics retain every "
        "image, including localization failures and rejected predictions.",
        "",
        "| Protocol | Train images / users | Validation images / users | Test images / users | Shared users: train-val / train-test / val-test |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for protocol in PROTOCOLS:
        detail = summary["protocols"][protocol]
        counts = detail["counts"]
        sizes = [f"{counts[split]['images']:,} / {counts[split]['users']:,}" for split in ("train", "val", "test")]
        overlap = " / ".join(str(detail["user_overlap"].get(key, 0)) for key in ("train_val", "train_test", "val_test"))
        lines.append(f"| {PROTOCOL_NAMES[protocol]} | {' | '.join(sizes)} | {overlap} |")
    lines += [
        "",
        "A splits by image. B keeps each user's images in a single partition.",
        "",
        "## Held-out results with the final rejection policy",
        "",
        *_table(experiments),
        "",
        "- False movement is a FORWARD, LEFT or RIGHT output on a true NO_COMMAND input. "
        "This is the false-command rate requested in the course brief.",
        "- The broader false-command metric also counts an unintended STOP.",
        "- A missed command is a valid command input whose final output is NO_COMMAND.",
        "- Command recall counts exactly correct outputs among inputs with one of the four valid commands.",
        "",
        "## CPU benchmark",
        "",
        *_cpu_text(summary),
        "",
        "## Generalization across users",
        "",
        *_generalization_text(experiments),
        "",
        "A single seed and two different sets of test images limit what can be inferred "
        "about the effect of splitting by user.",
        "",
        "## Rejection ablation",
        "",
        "The baseline removes the probability and margin thresholds. It retains hand detection, "
        "ambiguity handling and the learned NO_COMMAND class. Both policies are evaluated using "
        "the same fitted model and test images.",
        "",
        "| Protocol / method | Accuracy | False movement | False command incl. STOP | Missed command |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for item in experiments:
        baseline, final = item["baseline_test"], item["test"]
        metrics = ("accuracy", "false_movement_rate", "false_command_rate", "missed_command_rate")
        values = [f"{_percent(baseline[key])} to {_percent(final[key])}" for key in metrics]
        label = f"{PROTOCOL_NAMES[item['protocol']]} / {METHOD_NAMES[item['method']]}"
        lines.append(f"| {label} | {' | '.join(values)} |")
    lines += [
        "",
        "The `stop_to_movement_count` field in each test record tracks unsafe conversions of STOP. "
        "Observed error rates describe the evaluated images.",
        "",
        *_failure_reason_table(root, experiments),
        "## Evidence",
        "",
        "- `comparison.csv` and `comparison.json` contain the benchmark records.",
        "- `*_test_predictions.csv` contains every test decision, baseline output and rejection reason.",
        "- `overview.png`, `confusion_matrices.png` and `rejection_comparison.png` summarize the results.",
        "- `failure_cases.png` shows examples selected by image ID from the logged errors.",
        "",
    ]
    return "\n".join(lines)


def _setup_plotting(root: Path):
    os.environ["MPLCONFIGDIR"] = str(root / ".cache" / "matplotlib")
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_root = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in ("msyh.ttc", "segoeui.ttf", "arial.ttf"):
        path = font_root / name
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(path)).get_name()
            break
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
                         "savefig.dpi": 160, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _overview(plt, experiments: list[dict], destination: Path) -> None:
    import numpy as np
    from matplotlib.ticker import PercentFormatter

    labels = [f"{'A' if item['protocol'] == 'A_random' else 'B'}\n{PLOT_METHODS[item['method']]}" for item in experiments]
    x, width = np.arange(4), 0.36
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.1), layout="constrained")
    for offset, key, label, color in ((-width / 2, "accuracy", "Accuracy", "#2878b5"),
                                       (width / 2, "macro_f1", "Macro F1", "#36a88c")):
        values = [_number(item["test"][key]) for item in experiments]
        bars = axes[0].bar(x + offset, values, width, label=label, color=color)
        axes[0].bar_label(bars, labels=[f"{value:.1%}" for value in values], fontsize=8, padding=3)
    axes[0].set(title="Recognition on held-out test images", ylim=(0, 1.12))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(loc="upper left", fontsize=9)
    for offset, key, label, color in ((-width / 2, "false_movement_rate", "False movement", "#d6604d"),
                                       (width / 2, "false_command_rate", "False command incl. STOP", "#e7a44a")):
        values = [_number(item["test"][key]) for item in experiments]
        bars = axes[1].bar(x + offset, values, width, label=label, color=color)
        axes[1].bar_label(bars, labels=[f"{value:.1%}" for value in values], fontsize=8, padding=3)
    axes[1].set(title="Commands when none was intended", ylim=(0, max(0.08, max(
        _number(item["test"]["false_command_rate"]) for item in experiments) * 1.5)))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(loc="upper left", fontsize=8)
    for offset, key, label, color in ((-width / 2, "mean_ms", "Mean", "#5c6ba8"),
                                       (width / 2, "p95_ms", "P95", "#91a2d0")):
        values = [_number(item["cpu_latency"][key]) for item in experiments]
        bars = axes[2].bar(x + offset, values, width, label=label, color=color)
        axes[2].bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
    axes[2].set(title="Complete image-to-command CPU time", ylabel="Milliseconds")
    axes[2].legend(loc="upper left", fontsize=9)
    axes[2].margins(y=0.25)
    for axis in axes:
        axis.set_xticks(x, labels, fontsize=9)
        axis.grid(axis="y", alpha=0.18)
        axis.set_axisbelow(True)
    figure.suptitle("Two recognition methods under random-image (A) and subject-independent (B) evaluation", fontsize=14)
    figure.savefig(destination)
    plt.close(figure)


def _confusion(plt, experiments: list[dict], destination: Path) -> None:
    import numpy as np

    figure, axes = plt.subplots(2, 2, figsize=(12.4, 10.5), layout="constrained")
    for axis, item in zip(axes.flat, experiments):
        if list(item["test"].get("command_order", COMMAND_ORDER)) != COMMAND_ORDER:
            raise ValueError("Confusion-matrix command order differs from the report labels")
        matrix = np.asarray(item["test"]["confusion_matrix"], dtype=int)
        if matrix.shape != (5, 5):
            raise ValueError("Expected a five-command confusion matrix")
        normalized = np.divide(matrix, matrix.sum(axis=1, keepdims=True),
                               out=np.zeros_like(matrix, dtype=float), where=matrix.sum(axis=1, keepdims=True) != 0)
        image = axis.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        for row in range(5):
            for column in range(5):
                value = normalized[row, column]
                axis.text(column, row, f"{matrix[row, column]}\n{value:.0%}",
                          ha="center", va="center", color="white" if value > 0.55 else "#152c43", fontsize=9)
        axis.set_xticks(range(5), COMMAND_LABELS, fontsize=9)
        axis.set_yticks(range(5), COMMAND_LABELS, fontsize=9)
        axis.set(xlabel="Predicted command", ylabel="True command",
                 title=f"{PLOT_PROTOCOLS[item['protocol']]} | {PLOT_METHODS[item['method']]}")
    figure.colorbar(image, ax=axes, label="Fraction within each true-command row", shrink=0.82)
    figure.suptitle("All test photos retained, including localization failure and rejection", fontsize=14)
    figure.savefig(destination)
    plt.close(figure)


def _rejection(plt, experiments: list[dict], destination: Path) -> None:
    import numpy as np
    from matplotlib.ticker import PercentFormatter

    labels = [f"{'A' if item['protocol'] == 'A_random' else 'B'}\n{PLOT_METHODS[item['method']]}" for item in experiments]
    x, width = np.arange(4), 0.36
    figure, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    for axis, key, title in zip(axes, ("false_movement_rate", "false_command_rate", "missed_command_rate"),
                                ("False movement on NO_COMMAND photos", "Any false command on NO_COMMAND photos", "Valid commands rejected as NO_COMMAND")):
        for offset, section, label, color in ((-width / 2, "baseline_test", "Without confidence rejection", "#9aa7b2"),
                                              (width / 2, "test", "With rejection", "#2878b5")):
            values = [_number(item[section][key]) for item in experiments]
            bars = axis.bar(x + offset, values, width, label=label, color=color)
            axis.bar_label(bars, labels=[f"{value:.1%}" for value in values], fontsize=8, padding=3)
        axis.set_xticks(x, labels, fontsize=9)
        axis.set_title(title, fontsize=11)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.margins(y=0.35)
        axis.grid(axis="y", alpha=0.18)
        axis.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=10)
    figure.suptitle("Rejection changes false-command risk and missed-command rate", fontsize=14)
    figure.savefig(destination)
    plt.close(figure)


def _failure_cases(plt, root: Path, experiments: list[dict], destination: Path) -> None:
    from PIL import Image

    figure, axes = plt.subplots(4, 2, figsize=(10, 17), layout="constrained")
    for row_index, item in enumerate(experiments):
        path = Path(item["predictions_path"])
        if not path.is_absolute():
            path = root / path
        with path.open(encoding="utf-8-sig", newline="") as stream:
            failures = [row for row in csv.DictReader(stream) if row["true_command"] != row["command"]]
        failures.sort(key=lambda row: row.get("image_id", row["relative_path"]))
        for column in range(2):
            axis = axes[row_index, column]
            axis.axis("off")
            heading = f"{'A / random' if item['protocol'] == 'A_random' else 'B / unseen users'} | {PLOT_METHODS[item['method']]}"
            if column >= len(failures):
                axis.text(0.5, 0.5, "No additional failure in this test set", transform=axis.transAxes,
                          ha="center", va="center", color="#526579")
                axis.set_title(heading)
                continue
            failure = failures[column]
            photo = root / failure["relative_path"]
            with Image.open(photo) as opened:
                axis.imshow(opened.convert("RGB"))
            reason = textwrap.fill(failure.get("reason", ""), width=40)
            axis.set_title(f"{heading}\nTrue {failure['true_command']} -> predicted {failure['command']}\n{reason}", fontsize=10)
    figure.suptitle("First two failures per experiment in image-ID order (complete images, no cherry-picking)", fontsize=12)
    figure.savefig(destination)
    plt.close(figure)


def _readme(summary: dict, experiments: list[dict]) -> str:
    return "\n".join([
        "# Benchmark reproduction",
        "",
        f"The recorded comparison uses {summary['selection']['images']:,} images and seed {summary['selection']['seed']}.",
        "",
        *_table(experiments),
        "",
        "From the activated environment, run `python -m gesture_robot report` to regenerate the report "
        "and figures from the saved predictions. Run `python -m gesture_robot compare` to retrain and "
        "evaluate the fixed-pool benchmark. Retraining updates the models and reports in the extracted copy.",
        "",
        "Use `python scripts/check_comparison.py` to audit the saved experiments and "
        "`Run-Landmarks-Demo.cmd` or `Run-HOG-Demo.cmd` to see actual predictions drive the simulator.",
        "",
        "The full benchmark requires the full sample. Use `Download-Full-Dataset.cmd` before "
        "`python -m gesture_robot compare --full`.",
        "",
        "See [the benchmark report](reports/stage2/comparison_report.md) and [the submission guide](README.md).",
        "",
    ])


def generate_reports(root: Path, summary: dict) -> dict:
    """Write tables, explanatory Markdown, and PNGs using actual experiment records."""
    root = Path(root).resolve()
    destination = root / "reports" / "stage2"
    destination.mkdir(parents=True, exist_ok=True)
    experiments = _ordered_experiments(summary)
    rows = [_flat_row(item, summary) for item in experiments]
    csv_path = destination / "comparison.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report_path = destination / "comparison_report.md"
    report_path.write_text(_markdown_report(root, summary, experiments), encoding="utf-8")
    readme_path = root / "README_STAGE2.md"
    readme_path.write_text(_readme(summary, experiments), encoding="utf-8")
    plt = _setup_plotting(root)
    plots = {
        "overview": destination / "overview.png",
        "confusion_matrices": destination / "confusion_matrices.png",
        "rejection_comparison": destination / "rejection_comparison.png",
        "failure_cases": destination / "failure_cases.png",
    }
    _overview(plt, experiments, plots["overview"])
    _confusion(plt, experiments, plots["confusion_matrices"])
    _rejection(plt, experiments, plots["rejection_comparison"])
    _failure_cases(plt, root, experiments, plots["failure_cases"])
    return {"csv": str(csv_path), "report": str(report_path), "readme": str(readme_path),
            **{name: str(path) for name, path in plots.items()}}
