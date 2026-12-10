"""Describe local HaGRID pixels, annotations, fixed splits and existing predictions.

No training or threshold selection is performed. Annotation boxes are used only
for descriptive crop measurements and illustrations, never model inference.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gesture_robot.common import configure_runtime
configure_runtime()
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gesture_robot.vision import read_image, GESTURE_TO_COMMAND

OUT = ROOT / "reports/data_analysis"
SPLITS = ("train", "val", "test")
COMMANDS = ("FORWARD", "LEFT", "RIGHT", "STOP", "NO_COMMAND")
METRICS = ("hand_area_fraction", "hand_gray_mean", "background_edge_fraction")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    rows = list(rows)
    if not rows:
        return
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def describe(values):
    values = np.array([float(v) for v in values if v is not None and np.isfinite(float(v))])
    return {"n": len(values), **{name: float(value) for name, value in zip(
        ("min", "p10", "p25", "median", "p75", "p90", "max"),
        np.quantile(values, (0, .10, .25, .50, .75, .90, 1)))} ,
        "mean": float(values.mean()), "std": float(values.std())} if len(values) else {"n": 0}


def measure(row):
    image = read_image(ROOT / row["relative_path"])
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    labels, boxes = json.loads(row["labels_json"]), json.loads(row["bboxes_json"])
    candidates = [(box[2] * box[3], box) for label, box in zip(labels, boxes) if label == row["gesture"]]
    box = max(candidates, key=lambda item: item[0])[1] if candidates else None
    background = np.ones(gray.shape, dtype=np.uint8)
    for x, y, w, h in boxes:
        left, top = max(0, int(np.floor(x * width))), max(0, int(np.floor(y * height)))
        right, bottom = min(width, int(np.ceil((x+w)*width))), min(height, int(np.ceil((y+h)*height)))
        background[top:bottom, left:right] = 0
    edges = cv2.Canny(gray, 100, 200) > 0
    hand_area = hand_gray = None
    if box is not None:
        x, y, w, h = box
        left, top = max(0, int(np.floor(x*width))), max(0, int(np.floor(y*height)))
        right, bottom = min(width, int(np.ceil((x+w)*width))), min(height, int(np.ceil((y+h)*height)))
        crop = gray[top:bottom, left:right]
        if crop.size:
            hand_area, hand_gray = float(w*h), float(crop.mean())
    return {"image_id": row["image_id"], "relative_path": row["relative_path"],
            "gesture": row["gesture"], "user_id": row["user_id"],
            "true_command": GESTURE_TO_COMMAND.get(row["gesture"], "NO_COMMAND"),
            "width": width, "height": height, "hands_annotated": len(boxes),
            "has_no_gesture_hand": int("no_gesture" in labels),
            "target_box_available": int(box is not None),
            "hand_area_fraction": hand_area, "hand_gray_mean": hand_gray,
            "background_edge_fraction": float(edges[background > 0].mean()) if background.any() else None}


def savefig(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=180, facecolor="white", bbox_inches="tight")
    fig.savefig(OUT / (name + ".svg"), facecolor="white", bbox_inches="tight")
    plt.close(fig)


def write_report(summary, class_rows, command_rows, split_rows):
    full, selected = summary["full_images"], summary["selected_images"]
    lines = [
        "# Dataset distribution and error analysis",
        "",
        f"The local HaGRID sample has {full:,} photos from {summary['full_users']:,} users. "
        f"The fixed experiment pool has {selected:,} photos from {summary['selected_users']:,} users.",
        "",
        "Image-level ground truth comes from the gesture directory. Hand annotations can describe "
        "multiple hands in the same photo. A no_gesture annotation can coexist with a selected gesture.",
        "",
        "## Gesture and command composition",
        "",
        "| Gesture | Command | Full photos | Full users | Pool photos | Pool users |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in class_rows:
        lines.append(
            f"| {row['gesture']} | {row['command']} | {row['full_images']:,} | "
            f"{row['full_users']:,} | {row['selected_images']:,} | {row['selected_users']:,} |"
        )
    lines += [
        "",
        "Users can appear in several gesture directories. The pool intentionally oversamples command "
        "gestures relative to their aggregate share in the full sample.",
        "",
        "| Command | Full photos | Full share | Pool photos | Pool share |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in command_rows:
        a, b = row["full_images"], row["selected_images"]
        lines.append(f"| {row['command']} | {a:,} | {a/full:.2%} | {b:,} | {b/selected:.2%} |")
    lines += [
        "",
        "## User separation",
        "",
        "| Protocol | Partition | Photos | Users |",
        "| --- | --- | ---: | ---: |",
    ]
    for row in split_rows:
        lines.append(f"| {row['protocol']} | {row['split']} | {row['images']:,} | {row['users']:,} |")
    for name, record in summary["protocols"].items():
        count = record["test_images_with_training_user"]
        total = record["test_images"]
        lines.append(f"\n{name} has {count}/{total} test photos from training users ({count/total:.2%}).")
    lines += [
        "",
        "## Image proxies and error patterns",
        "",
        "Hand-box area describes the fraction of the image covered by the annotated target box. "
        "Mean grayscale inside that box is an appearance proxy. Canny edge density outside all hand "
        "boxes is a texture proxy. They describe observed image properties.",
        "",
        "The following groups use hand-area quartiles derived from Protocol B training photos. "
        "Reported test results come from the stored predictions.",
        "",
        "| Hand-area quartile | B test photos | Landmark accuracy | HOG accuracy | Hand not detected |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    records = {
        (row["method"], row["train_quartile_bin"]): row
        for row in summary["condition_analysis"]
        if row["protocol"] == "B_subject" and row["metric"] == "hand_area_fraction"
    }
    for quartile in range(1, 5):
        landmark = records["landmarks", quartile]
        hog = records["hog", quartile]
        lines.append(
            f"| Q{quartile} | {landmark['test_images']} | {landmark['accuracy']:.2%} | "
            f"{hog['accuracy']:.2%} | {landmark['no_hand']} |"
        )
    lines += [
        "",
        "These comparisons are descriptive. Other scene and gesture characteristics can vary between groups.",
        "",
        "## Files",
        "",
        "- `distribution_summary.json` records the full counts, proxy summaries and protocol results.",
        "- `condition_error_analysis.csv` contains accuracy, detection failures and false-movement counts.",
        "- The numbered charts summarize distributions, user overlap, proxy measurements and error patterns.",
        "- `variation_examples.csv` records the example-image IDs and selection rule.",
        "",
        "Source images come from HaGRID, Kapitanov et al., WACV 2024, in the 384p sample published "
        "by Christian J. Mills. See `data/DATASET_SOURCE.md` and `data/HaGRID_LICENSE_en_us.pdf`.",
        "",
        "To recompute the full pixel analysis, obtain the full sample using the download launcher "
        "and run `python scripts/analyze_dataset.py`.",
        "",
    ]
    (OUT / "distribution_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    rows = read_csv(ROOT / "data/manifest.csv")
    fingerprints = {"manifest": hashlib.sha256((ROOT / "data/manifest.csv").read_bytes()).hexdigest()}
    cache = OUT / "image_measurements.csv"
    cache_info = OUT / "image_measurements_meta.json"
    reused = cache.exists() and cache_info.exists() and json.loads(cache_info.read_text()).get("manifest_sha256") == fingerprints["manifest"]
    if reused:
        measurements = read_csv(cache)
        for row in measurements:
            for key in METRICS:
                row[key] = float(row[key]) if row[key] else None
            for key in ("width", "height", "hands_annotated", "has_no_gesture_hand", "target_box_available"):
                row[key] = int(row[key])
        print("Reused full-dataset pixel measurements", flush=True)
    else:
        measurements = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for index, result in enumerate(pool.map(measure, rows)):
                measurements.append(result)
                if (index+1) % 2000 == 0:
                    print(f"Measured {index+1}/{len(rows)} public images", flush=True)
        write_csv("image_measurements.csv", measurements)
        cache_info.write_text(json.dumps({"manifest_sha256": fingerprints["manifest"], "images": len(rows),
                             "algorithm": "gray crop mean; Canny 100/200 outside all annotated hand rectangles; v1"}, indent=2))
    assert len(measurements) == len(rows) == len({r["image_id"] for r in measurements})
    lookup = {r["image_id"]: r for r in measurements}
    protocols = {p: read_csv(ROOT / f"data/processed/stage2/{p}/splits.csv") for p in ("A_random", "B_subject")}
    ids = {p: {r["image_id"] for r in group} for p, group in protocols.items()}
    assert ids["A_random"] == ids["B_subject"]
    selected = [lookup[i] for i in sorted(ids["A_random"])]
    class_counts, class_rows = {}, []
    for gesture in sorted({r["gesture"] for r in rows}):
        full = [r for r in measurements if r["gesture"] == gesture]
        sub = [r for r in selected if r["gesture"] == gesture]
        entry = {"gesture": gesture, "command": GESTURE_TO_COMMAND.get(gesture, "NO_COMMAND"),
                 "full_images": len(full), "full_users": len({r["user_id"] for r in full}),
                 "selected_images": len(sub), "selected_users": len({r["user_id"] for r in sub})}
        class_counts[gesture] = entry
        class_rows.append(entry)
    write_csv("class_distribution.csv", class_rows)
    command_rows = [{"command": c, "full_images": sum(r["true_command"] == c for r in measurements),
                     "selected_images": sum(r["true_command"] == c for r in selected)} for c in COMMANDS]
    write_csv("command_distribution.csv", command_rows)
    summary = {"scope": "Descriptive analysis only; models, splits, thresholds and existing predictions unchanged",
               "full_images": len(rows), "full_users": len({r["user_id"] for r in rows}),
               "selected_images": len(selected), "selected_users": len({r["user_id"] for r in selected}),
               "class_distribution": class_rows, "command_distribution": command_rows,
               "images_per_user": describe(list(Counter(r["user_id"] for r in rows).values())),
               "users_with_multiple_images": sum(v > 1 for v in Counter(r["user_id"] for r in rows).values()),
               "images_with_no_gesture_hand": sum(r["has_no_gesture_hand"] for r in measurements),
               "images_with_multiple_hands": sum(r["hands_annotated"] > 1 for r in measurements),
               "missing_target_boxes": sum(not r["target_box_available"] for r in measurements),
               "full_measurements": {m: describe([r[m] for r in measurements]) for m in METRICS},
               "selected_measurements": {m: describe([r[m] for r in selected]) for m in METRICS},
               "protocols": {}, "fingerprints": fingerprints,
               "proxy_limits": {"hand_gray_mean": "Mean gray value INSIDE the annotated rectangle, includes surrounding pixels; not illumination or skin-tone ground truth",
                  "background_edge_fraction": "Canny edge density outside all hand rectangles; includes clothing, faces and room contents, not semantic background complexity",
                  "hand_area_fraction": "Annotated target-hand bbox width*height / image area; not camera distance ground truth"}}
    split_rows, proxy_rows = [], []
    for protocol, group in protocols.items():
        sets = {s: {r["user_id"] for r in group if r["split"] == s} for s in SPLITS}
        overlap = {f"{a}_{b}": len(sets[a] & sets[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
        if protocol == "B_subject":
            assert all(v == 0 for v in overlap.values())
        train_ids = {r["image_id"] for r in group if r["split"] == "train"}
        test_group = [r for r in group if r["split"] == "test"]
        assert not (train_ids & {r["image_id"] for r in test_group})
        seen_count = sum(r["user_id"] in sets["train"] for r in test_group)
        summary["protocols"][protocol] = {"user_overlap": overlap, "test_images_with_training_user": seen_count,
                     "test_images": len(test_group), "test_seen_user_fraction": seen_count/len(test_group), "splits": {}}
        for split in SPLITS:
            sub = [lookup[r["image_id"]] for r in group if r["split"] == split]
            counts = {c: sum(r["true_command"] == c for r in sub) for c in COMMANDS}
            split_rows.append({"protocol": protocol, "split": split, "images": len(sub), "users": len(sets[split]), **counts})
            measures = {m: describe([r[m] for r in sub]) for m in METRICS}
            summary["protocols"][protocol]["splits"][split] = {"images": len(sub), "users": len(sets[split]), "commands": counts, "measurements": measures}
            for metric, values in measures.items():
                proxy_rows.append({"protocol": protocol, "split": split, "metric": metric, **values})
        fingerprints[protocol] = hashlib.sha256((ROOT / f"data/processed/stage2/{protocol}/splits.csv").read_bytes()).hexdigest()
    write_csv("split_distribution.csv", split_rows)
    write_csv("split_proxy_distribution.csv", proxy_rows)
    condition_rows = []
    # Training-derived bins; test images are only summarized, never used to tune models.
    for protocol, group in protocols.items():
        train = [lookup[r["image_id"]] for r in group if r["split"] == "train"]
        for method in ("landmarks", "hog"):
            predictions = read_csv(ROOT / f"reports/stage2/{protocol}_{method}_test_predictions.csv")
            for metric in METRICS:
                limits = np.quantile([r[metric] for r in train if r[metric] is not None], (.25, .50, .75))
                for bin_index in range(4):
                    sub = [p for p in predictions if lookup[p["image_id"]][metric] is not None and
                           int(np.searchsorted(limits, lookup[p["image_id"]][metric], side="right")) == bin_index]
                    n = len(sub)
                    wrong = sum(p["command"] != p["true_command"] for p in sub)
                    no_command = [p for p in sub if p["true_command"] == "NO_COMMAND"]
                    false_moves = sum(p["command"] in ("FORWARD", "LEFT", "RIGHT") for p in no_command)
                    condition_rows.append({"protocol": protocol, "method": method, "metric": metric, "train_quartile_bin": bin_index+1,
                        "train_q25": float(limits[0]), "train_q50": float(limits[1]), "train_q75": float(limits[2]),
                        "test_images": n, "errors": wrong, "accuracy": (n-wrong)/n if n else None,
                        "no_hand": sum(p["reason"] == "no_hand" for p in sub),
                        "no_command_images": len(no_command), "false_movements": false_moves,
                        "false_movement_rate": false_moves/len(no_command) if no_command else None})
    write_csv("condition_error_analysis.csv", condition_rows)
    summary["condition_analysis"] = condition_rows
    validation = {"status": "passed", "full_rows": len(rows), "selected_rows": len(selected),
                  "same_image_pool_A_B": ids["A_random"] == ids["B_subject"],
                  "checks": {}, "models_or_thresholds_modified": False}
    comparison = json.loads((ROOT / "reports/stage2/comparison.json").read_text(encoding="utf-8"))
    for exp in comparison["experiments"]:
        p,m=exp["protocol"],exp["method"]
        for metric in METRICS:
            grouped=[r for r in condition_rows if r["protocol"]==p and r["method"]==m and r["metric"]==metric]
            n=sum(r["test_images"] for r in grouped); errors=sum(r["errors"] for r in grouped)
            assert n==exp["test"]["images"]
            assert abs((n-errors)/n-exp["test"]["accuracy"])<1e-10
            assert sum(r["false_movements"] for r in grouped)==exp["test"]["false_movement_count"]
            validation["checks"][f"{p}/{m}/{metric}"]={"images":n,"errors":errors,"matches_original_metrics":True}
    (OUT / "analysis_validation.json").write_text(json.dumps(validation,indent=2)+"\n",encoding="utf-8")
    (OUT / "distribution_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    write_report(summary, class_rows, command_rows, split_rows)

    colors = ("#2166ac", "#e78b35", "#359a80", "#9b6aac", "#66758c")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    names = list(class_counts)
    for ax, key, title in zip(axes, ("full_images", "selected_images"), ("Full HaGRID sample: 31,833 images", "Fixed experiment pool: 2,380 images")):
        ax.bar(range(len(names)), [class_counts[n][key] for n in names], color=[colors[0] if n in GESTURE_TO_COMMAND else colors[4] for n in names])
        ax.set_xticks(range(len(names)), names, rotation=65, ha="right")
        ax.set_ylabel("Images"); ax.set_title(title)
    fig.tight_layout(); savefig(fig, "01_gesture_distribution")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    x = np.arange(5)
    for offset, key, label in ((-.18, "full_images", "Full sample"), (.18, "selected_images", "Experiment pool")):
        counts = np.array([r[key] for r in command_rows]); values = counts/counts.sum()*100
        axes[0].bar(x+offset, values, .36, label=label)
    axes[0].set_xticks(x, [c.replace("_", "\n") for c in COMMANDS], fontsize=8); axes[0].set_ylabel("Images (%)"); axes[0].legend(fontsize=8)
    axes[0].set_title("Gesture balance != command balance")
    user_counts = list(Counter(r["user_id"] for r in rows).values())
    axes[1].hist(user_counts, bins=np.arange(.5, max(user_counts)+1.5), color=colors[2]); axes[1].set_xlabel("Images per user"); axes[1].set_ylabel("Users"); axes[1].set_title("Subject sample density")
    data = np.array([[summary["protocols"][p]["user_overlap"][key] for key in ("train_val", "train_test", "val_test")] for p in protocols])
    axes[2].imshow(data, cmap="Blues", vmin=0, vmax=max(1, data.max()), aspect="auto")
    for (i, j), value in np.ndenumerate(data): axes[2].text(j, i, str(value), ha="center", va="center", color="white" if value > data.max()/2 else "black")
    axes[2].set_yticks([0,1], ["A random", "B subject"]); axes[2].set_xticks([0,1,2], ["Train/val", "Train/test", "Val/test"]); axes[2].set_title("Overlapping users")
    fig.tight_layout(); savefig(fig, "02_commands_users_overlap")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, protocol in zip(axes, protocols):
        bottom = np.zeros(3)
        for command, color in zip(COMMANDS, colors):
            values = [summary["protocols"][protocol]["splits"][s]["commands"][command] for s in SPLITS]
            ax.bar(SPLITS, values, bottom=bottom, label=command.replace("_", " "), color=color); bottom += values
        ax.set_title(protocol); ax.set_ylabel("Images")
    axes[1].legend(fontsize=8, loc="upper right"); fig.tight_layout(); savefig(fig, "03_split_command_distribution")

    labels = ("Annotated hand box area (%)", "Hand-box mean gray value (0-255)", "Non-hand-box Canny edges (%)")
    factors = (100, 1, 100)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, metric, label, factor in zip(axes, METRICS, labels, factors):
        bins = np.histogram_bin_edges([r[metric]*factor for r in measurements if r[metric] is not None], bins=35)
        for group, name, color in ((measurements, "Full", colors[4]), (selected, "Pool", colors[2])):
            values = np.array([r[metric] for r in group if r[metric] is not None])*factor
            ax.hist(values, bins=bins, density=True, histtype="step", linewidth=1.8, label=name, color=color)
        ax.set_xlabel(label); ax.set_ylabel("Probability density"); ax.legend()
    fig.suptitle("Image measurements are proxies, not illumination / background labels", fontsize=12)
    fig.tight_layout(); savefig(fig, "04_image_proxy_distributions")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, metric, label in zip(axes, METRICS, labels):
        for protocol, method, color, style in (("A_random", "landmarks", colors[0], "-"), ("A_random", "hog", colors[1], "-"),
                                               ("B_subject", "landmarks", colors[0], "--"), ("B_subject", "hog", colors[1], "--")):
            sub = [r for r in condition_rows if r["protocol"] == protocol and r["method"] == method and r["metric"] == metric]
            ax.plot(range(1,5), [100*r["accuracy"] if r["accuracy"] is not None else np.nan for r in sub], style, color=color, marker="o", label=f"{protocol[0]} / {method}")
            for r in sub:
                if metric == METRICS[0] and protocol == "B_subject" and method == "landmarks":
                    ax.annotate(f"n={r['test_images']}", (r["train_quartile_bin"], 100*r["accuracy"]), xytext=(0,6), textcoords="offset points", ha="center", fontsize=7)
        ax.set_xticks(range(1,5), ("Q1 low", "Q2", "Q3", "Q4 high")); ax.set_ylim(0, 105); ax.set_xlabel(label); ax.set_ylabel("Test accuracy (%)")
    axes[2].legend(fontsize=8); fig.suptitle("Training-defined quartile bins; descriptive association, not causal attribution", fontsize=12)
    fig.tight_layout(); savefig(fig, "05_condition_error_analysis")

    examples = []
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    for i, (metric, label, factor) in enumerate(zip(METRICS, labels, factors)):
        candidates = sorted([r for r in measurements if r["gesture"] == "palm" and r[metric] is not None], key=lambda r: (r[metric], r["image_id"]))
        for j, quantile in enumerate((.10, .50, .90)):
            row = candidates[round((len(candidates)-1)*quantile)]
            original = next(r for r in rows if r["image_id"] == row["image_id"])
            image = read_image(ROOT / row["relative_path"])
            for hand_label, box in zip(json.loads(original["labels_json"]), json.loads(original["bboxes_json"])):
                if hand_label != "palm": continue
                x,y,w,h=box; height,width=image.shape[:2]
                cv2.rectangle(image, (round(x*width),round(y*height)), (round((x+w)*width),round((y+h)*height)), (50,210,50), 2)
            ax=axes[i,j]; ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)); ax.axis("off")
            ax.set_title(f"{metric}\nP{int(quantile*100)}: {row[metric]*factor:.2f}\n{row['image_id'][:8]} / palm", fontsize=10)
            examples.append({"metric":metric,"quantile":quantile,"image_id":row["image_id"],"relative_path":row["relative_path"],"value":row[metric],"selection":"nearest rank within palm; independent of recognition output"})
    fig.suptitle("Public HaGRID examples: fixed palm gesture, annotation boxes in green",fontsize=13)
    fig.tight_layout(); savefig(fig,"06_public_variation_examples")
    write_csv("variation_examples.csv",examples)
    print(json.dumps({"status":"completed","images":len(rows),"selected_images":len(selected),"output":str(OUT),"all_images_measured":True}),flush=True)


if __name__ == "__main__":
    main()
