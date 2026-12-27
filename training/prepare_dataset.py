"""VisionAssist: create a checked YOLO detection dataset without editing raw files.

Place this script in VisionAssist/training/ and run it with the project's venv.
Dependencies: PyYAML and Pillow (normally installed with Ultralytics).
"""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image

CLASSES = ["staircase", "pothole", "open_manhole", "pedestrian_crossing",
           "elevator", "closed_door", "open_door"]
# Verify IDs against the actual export before using any mapping.
SOURCES = {
    "staircase": (["downstair", "upstair"], {0: 0, 1: 0}),
    "pothole": (["-", "POTHOLE DETECTION - v3 2024-02-20 3-40pm", "object"], {0: 1}),
    "open_manhole": (["Manhole", "Open-Manholes", "pothole"], {1: 2, 2: 1}),
    "pedestrian_crossing": (["Zebra-Crossing"], {0: 3}),
    "elevator": (["elevator"], {0: 4}),
    "closed_door": (["Closed Door", "Open Door"], {0: 5, 1: 6}),
}
SPLITS = ("train", "val", "test")
RATIOS = (0.7, 0.2, 0.1)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42


def source_name(path):
    return path.stem.split(".rf.", 1)[0].lower()


def group_name(path):
    name = source_name(path)
    # Conservative grouping of recognizable video frame sequences.
    # Match known exports such as IMG_2988_MOV-8 and 03_0760_filename1322.
    name = re.sub(r"(?i)([_-](?:mov|mp4|avi|mkv))[-_]\d+(?:_jpg|_png|_jpeg)?$", r"\1", name)
    name = re.sub(r"(?i)([_-]filename)\d+(?:_jpg|_png|_jpeg)?$", r"\1", name)
    return name


def bounds(line, old_count):
    parts = line.split()
    old = int(parts[0])
    if not 0 <= old < old_count:
        raise ValueError("unknown class ID")
    v = list(map(float, parts[1:]))
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in v):
        raise ValueError("invalid coordinate")
    if len(v) == 4:
        x, y, w, h = v
        if w <= 0 or h <= 0:
            raise ValueError("empty box")
        a, b, c, d = x-w/2, y-h/2, x+w/2, y+h/2
    elif len(v) >= 6 and len(v) % 2 == 0:
        xs, ys = v[::2], v[1::2]
        a, b, c, d = min(xs), min(ys), max(xs), max(ys)
    else:
        raise ValueError("invalid annotation shape")
    a, b, c, d = max(0, a), max(0, b), min(1, c), min(1, d)
    if c-a < 1e-6 or d-b < 1e-6:
        raise ValueError("degenerate box")
    return old, ((a+c)/2, (b+d)/2, c-a, d-b)


def read_labels(path, source):
    if not path.is_file():
        return None, "missing_labels"
    expected, mapping = SOURCES[source]
    rows = set()
    try:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            old, box = bounds(line, len(expected))
            if old not in mapping:
                if source == "open_manhole" and old == 0:
                    continue  # ordinary manhole is not a target
                return None, "ambiguous_label"
            rows.add(str(mapping[old]) + " " + " ".join(f"{x:.6f}" for x in box))
    except (ValueError, IndexError, OSError, UnicodeError):
        return None, "invalid_label"
    return tuple(sorted(rows)), None


def image_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def readable(path):
    try:
        with Image.open(path) as im:
            im.load()
            return im.width >= 10 and im.height >= 10
    except (OSError, ValueError, Image.DecompressionBombError):
        return False


class UnionFind:
    def __init__(self):
        self.parents = {}

    def find(self, key):
        self.parents.setdefault(key, key)
        if self.parents[key] != key:
            self.parents[key] = self.find(self.parents[key])
        return self.parents[key]

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parents[max(a, b)] = min(a, b)


def load_sources(raw, root):
    buckets = defaultdict(list)
    exclusions = []
    counts = Counter()
    source_meta = {}
    groups = UnionFind()

    def reject(record, reason):
        exclusions.append({"image": str(record["path"].relative_to(root)),
                           "reason": reason})
        counts[reason] += 1

    for source, (expected, _) in SOURCES.items():
        folder = raw / source
        config = yaml.safe_load((folder / "data.yaml").read_text(encoding="utf-8-sig"))
        names = config["names"]
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names, key=int)]
        if names != expected or config.get("nc", len(names)) != len(expected):
            raise ValueError(f"{source}: unexpected class list {names!r}; expected {expected!r}")
        source_meta[source] = config.get("roboflow", {})
        stats = Counter()
        for split in ("train", "valid", "val", "test"):
            images = folder / split / "images"
            if not images.is_dir():
                continue
            labels = images.parent / "labels"
            paths = sorted(p for p in images.iterdir() if p.is_file()
                           and p.suffix.lower() in EXTENSIONS)
            stems = {p.stem for p in paths}
            stats["orphan_labels"] += sum(p.stem not in stems for p in labels.glob("*.txt"))
            for path in paths:
                counts["scanned"] += 1
                stats["images"] += 1
                key = (source, group_name(path))
                groups.find(key)
                rows, error = read_labels(labels / (path.stem + ".txt"), source)
                record = {"path": path, "source": source, "split": split,
                          "group": key, "stem": source_name(path), "labels": rows,
                          "error": error}
                try:
                    digest = image_hash(path)
                except OSError:
                    reject(record, "unreadable_image")
                    continue
                record["sha256"] = digest
                if buckets[digest]:
                    groups.union(key, buckets[digest][0]["group"])
                buckets[digest].append(record)
        if not stats["images"]:
            raise ValueError(f"No images in {folder}")
        print(f"{source}: {stats['images']} images, {stats['orphan_labels']} orphan labels")
        source_meta[source]["scan"] = dict(stats)

    accepted = []
    for records in buckets.values():
        # Discard the whole exact-duplicate bucket if any valid label sets disagree
        # or any copy has an ambiguous/invalid annotation. Missing copies can be
        # ignored when another exact copy has valid annotations.
        good = [r for r in records if r["error"] is None]
        errors = {r["error"] for r in records} - {None, "missing_labels"}
        if errors:
            for r in records:
                reject(r, "duplicate_or_single_" + sorted(errors)[0])
            continue
        if len({r["labels"] for r in good}) > 1:
            for r in records:
                reject(r, "conflicting_duplicate")
            continue
        if not good:
            for r in records:
                reject(r, r["error"] or "missing_labels")
            continue
        # Empty target labels are excluded until manually reviewed.
        if not good[0]["labels"]:
            for r in records:
                reject(r, "unreviewed_negative")
            continue
        # Prefer original holdout copies if duplicates agree.
        good.sort(key=lambda r: (r["split"] == "train", str(r["path"])))
        chosen = good[0]
        if not readable(chosen["path"]):
            reject(chosen, "unreadable_image")
        else:
            chosen["group"] = groups.find(chosen["group"])
            accepted.append(chosen)
            counts["accepted"] += 1
        for r in records:
            if r is not chosen:
                reject(r, "missing_labels" if r["error"] else "exact_duplicate")
    return accepted, exclusions, counts, source_meta


def split_groups(records):
    grouped = defaultdict(list)
    for r in records:
        grouped[r["group"]].append(r)
    if len(grouped) < 3:
        raise ValueError("Need at least three independent source groups")
    # Each vector includes number of images, class-positive image counts,
    # and source dataset counts. Multi-label images count for every class.
    def vector(items):
        c = Counter()
        for r in items:
            c.update({int(x.split()[0]) for x in r["labels"]})
        return [len(items)] + [c[i] for i in range(len(CLASSES))] + [
            sum(r["source"] == s for r in items) for s in SOURCES]
    vectors = {g: vector(items) for g, items in grouped.items()}
    totals = [sum(v[i] for v in vectors.values()) for i in range(1+len(CLASSES)+len(SOURCES))]
    if any(x == 0 for x in totals[1:8]):
        raise ValueError("A target class has no usable images: " +
                         ", ".join(CLASSES[i] for i in range(7) if not totals[i+1]))
    dim = len(totals)
    class_groups = [sum(v[i+1] > 0 for v in vectors.values()) for i in range(7)]
    # Optimize global image proportions and per-class coverage. The objective is
    # heuristic: grouped video sources can make exact ratios impossible.
    targets = [[t*r for t in totals] for r in RATIOS]
    weights = [3.0] + [2.0]*7 + [0.5]*len(SOURCES)
    def cost(row, s):
        out = sum(weights[i]*((row[i]-targets[s][i])/max(1, totals[i]))**2
                  for i in range(dim))
        if not row[0]:
            out += 30
        for i in range(7):
            if row[i+1] == 0:
                out += (100 if s == 0 else (8 if s == 1 else 4))
        return out
    rng = random.Random(SEED)
    best = None
    for trial in range(16):
        order = list(grouped)
        rng.shuffle(order)
        # Rare-class and large groups first, with reproducible varying tie breaks.
        order.sort(key=lambda g: max(
            [1/class_groups[i] for i in range(7) if vectors[g][i+1]] or [0]) +
            0.2*vectors[g][0]/totals[0] + rng.random()*0.03, reverse=True)
        rows = [[0]*dim for _ in SPLITS]
        assignments = {}
        for g in order:
            v = vectors[g]
            options = []
            for s in range(3):
                new = [a+b for a,b in zip(rows[s], v)]
                options.append(cost(new, s)-cost(rows[s], s))
            choices = list(range(3))
            rng.shuffle(choices)
            s = min(choices, key=lambda i: options[i])
            assignments[g] = s
            rows[s] = [a+b for a,b in zip(rows[s], v)]
        # A few local improvement passes (move entire source groups only).
        for _ in range(2):
            rng.shuffle(order)
            for g in order:
                a = assignments[g]
                v = vectors[g]
                before = cost(rows[a], a)
                minus = [x-y for x,y in zip(rows[a], v)]
                best_delta, target = 0, a
                for b in range(3):
                    if b == a:
                        continue
                    plus = [x+y for x,y in zip(rows[b], v)]
                    delta = cost(minus,a)+cost(plus,b)-before-cost(rows[b],b)
                    if delta < best_delta-1e-9:
                        best_delta, target = delta, b
                if target != a:
                    rows[a] = minus
                    rows[target] = [x+y for x,y in zip(rows[target],v)]
                    assignments[g] = target
        score = sum(cost(row,s) for s,row in enumerate(rows))
        if best is None or score < best[0]:
            best = (score, assignments, rows)
    _, assignments, rows = best
    if not all(rows[0][1:8]) or any(not row[0] for row in rows):
        raise ValueError("Cannot create three nonempty grouped splits with all classes in training")
    # Keep all training records but at most one variant of a source filename in
    # validation/test. Prefer existing holdout files and more represented classes.
    result = {s: [] for s in SPLITS}
    for g, items in grouped.items():
        name = SPLITS[assignments[g]]
        if name == "train":
            result[name].extend(items)
        else:
            variants = defaultdict(list)
            for r in items:
                variants[(r["source"], r["stem"])].append(r)
            for copies in variants.values():
                copies.sort(key=lambda r: (r["split"] == "train",
                    -len({x.split()[0] for x in r["labels"]}), str(r["path"])))
                result[name].append(copies[0])
    return result, dict(zip(CLASSES, class_groups))


def export_dataset(root, output, sets, exclusions, stats, meta, class_groups):
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new --name; nothing overwritten.")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".visionassist-", dir=output.parent))
    warnings = [
        "Filename grouping and SHA-256 reduce known leakage, but don't detect every near duplicate or shared scene.",
        "Original source splits were rebuilt; holdout images are not an independently collected test set.",
        "Evaluation retains one variant per source filename; its original/augmented status is not guaranteed.",
        "Visual annotation semantics, news graphics, and missing target objects need manual review.",
        "Class counts are imbalanced. Evaluate per-class recall and collect more rare-class images.",
        "The model is a research prototype, not a safe navigation or hazard-avoidance aid.",
    ]
    manifest = []
    summary = {}
    hashes, group_splits = set(), {}
    try:
        for split, records in sets.items():
            images = stage / "images" / split
            labels = stage / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            counts, positive = Counter(), Counter()
            for r in sorted(records, key=lambda x: str(x["path"])):
                digest = r["sha256"]
                group = r["group"]
                if digest in hashes:
                    raise ValueError("Exact duplicate in output")
                hashes.add(digest)
                if group_splits.setdefault(group, split) != split:
                    raise ValueError("Group leakage in output")
                stem = r["source"] + "_" + digest
                dest = images / (stem + r["path"].suffix.lower())
                shutil.copy2(r["path"], dest)
                if image_hash(dest) != digest:
                    raise ValueError(f"Copy verification failed: {dest}")
                label = labels / (stem + ".txt")
                label.write_text("\n".join(r["labels"])+"\n", encoding="utf-8")
                for line in label.read_text().splitlines():
                    if len(line.split()) != 5:
                        raise ValueError(f"Invalid output label: {label}")
                    cid, _ = bounds(line, len(CLASSES))
                    counts[cid] += 1
                positive.update({int(x.split()[0]) for x in r["labels"]})
                manifest.append({"split": split, "source": r["source"],
                    "original_split": r["split"], "original_image": str(r["path"].relative_to(root)),
                    "group": "/".join(group), "sha256": digest,
                    "output_image": f"images/{split}/{dest.name}",
                    "output_label": f"labels/{split}/{label.name}"})
            if len(list(images.iterdir())) != len(list(labels.iterdir())) or not records:
                raise ValueError(f"Invalid or empty output split: {split}")
            summary[split] = {"images": len(records),
                "objects": {name: counts[i] for i,name in enumerate(CLASSES)},
                "positive_images": {name: positive[i] for i,name in enumerate(CLASSES)}}
            for i, name in enumerate(CLASSES):
                if positive[i] == 0:
                    warnings.append(f"{split}: no {name} examples; cannot evaluate this class in this split.")
                    if split == "train":
                        raise ValueError(warnings[-1])
        config = {"path": output.as_posix(), "train": "images/train",
                  "val": "images/val", "test": "images/test",
                  "nc": len(CLASSES), "names": CLASSES}
        (stage / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        def write_csv(name, rows, fields):
            with (stage / name).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        write_csv("manifest.csv", manifest, list(manifest[0]))
        write_csv("excluded.csv", exclusions, ["image", "reason"])
        total = sum(len(x) for x in sets.values())
        report = {"seed": SEED, "target_ratios": dict(zip(SPLITS,RATIOS)),
                  "actual_ratios": {s: len(sets[s])/total for s in SPLITS},
                  "cleaning": dict(stats), "holdout_variants_not_exported": stats["accepted"]-total,
                  "exported_images": total, "splits": summary,
                  "source_groups_per_class": class_groups, "sources": meta,
                  "warnings": warnings}
        (stage / "dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (stage / "SOURCES.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print("\nCleaning:", dict(stats))
    print(f"Exported images: {total} (holdout variants omitted: {stats['accepted']-total})")
    print("\nClass                 train     val    test  (object counts)")
    for name in CLASSES:
        print(f"{name:22}" + "".join(f"{summary[s]['objects'][name]:8}" for s in SPLITS))
    print(f"{'Images':22}" + "".join(f"{summary[s]['images']:8}" for s in SPLITS))
    print("\nWarnings:")
    for warning in warnings:
        print("-", warning)
    print("\nDATASET READY:", output / "data.yaml")
    print("Detailed report:", output / "dataset_report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="VisionAssist project directory")
    parser.add_argument("--name", default="visionassist_v1", help="New processed dataset folder name")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("--name must contain letters, numbers, underscores or hyphens only")
    root = args.root.resolve()
    raw = root / "datasets" / "raw"
    output = root / "datasets" / "processed" / args.name
    if output.exists():
        raise FileExistsError(f"{output} already exists. Use --name visionassist_v2.")
    if not raw.is_dir():
        raise FileNotFoundError(raw)
    if raw.resolve() in output.resolve().parents:
        raise ValueError("Output must not be inside raw datasets")
    print("VisionAssist dataset preparation (raw files are read-only)")
    records, rejected, stats, meta = load_sources(raw, root)
    print(f"Accepted {len(records)} images; assigning whole source groups...")
    sets, group_counts = split_groups(records)
    export_dataset(root, output, sets, rejected, stats, meta, group_counts)


if __name__ == "__main__":
    main()
