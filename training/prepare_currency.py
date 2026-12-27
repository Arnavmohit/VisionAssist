from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image

import hashlib
import shutil
import math
import re
import yaml

ROOT = Path(__file__).resolve().parent.parent

RAW = ROOT / "datasets" / "currency"
OUTPUT = ROOT / "datasets" / "currency_processed"

CLASSES = [
    "100rs", "10rs", "200rs",
    "20rs", "500rs", "50rs"
]

SPLITS = ["train", "valid", "test"]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

config = yaml.safe_load(
    (RAW / "data.yaml").read_text()
)

if config["names"] != CLASSES:
    raise RuntimeError("Unexpected currency classes")

if OUTPUT.exists():
    raise RuntimeError("Processed currency folder already exists")

records = []
stats = Counter()
parents = {}
hash_groups = {}


def find(key):

    parents.setdefault(key, key)

    if parents[key] != key:
        parents[key] = find(parents[key])

    return parents[key]


def union(a, b):

    a, b = find(a), find(b)

    if a != b:
        parents[b] = a


def convert_label(line):

    parts = line.split()

    cid = int(parts[0])
    values = list(map(float, parts[1:]))

    if not 0 <= cid < len(CLASSES):
        raise ValueError("Invalid class")

    if not all(
        math.isfinite(v) and 0 <= v <= 1
        for v in values
    ):
        raise ValueError("Invalid coordinates")

    if len(values) == 4:

        x, y, w, h = values

        x1 = max(0, x - w / 2)
        y1 = max(0, y - h / 2)
        x2 = min(1, x + w / 2)
        y2 = min(1, y + h / 2)

    elif len(values) >= 6 and len(values) % 2 == 0:

        xs = values[::2]
        ys = values[1::2]

        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)

    else:
        raise ValueError("Invalid annotation format")

    w = x2 - x1
    h = y2 - y1

    if w <= 0.000001 or h <= 0.000001:
        raise ValueError("Invalid bounding box")

    x = (x1 + x2) / 2
    y = (y1 + y2) / 2

    return f"{cid} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"


print("Scanning currency dataset...")

for split in SPLITS:

    images_dir = RAW / split / "images"
    labels_dir = RAW / split / "labels"

    for image_path in sorted(images_dir.glob("*")):

        if image_path.suffix.lower() not in EXTENSIONS:
            continue

        stats["scanned"] += 1

        digest = hashlib.sha256(
            image_path.read_bytes()
        ).hexdigest()

        group = image_path.stem.split(".rf.")[0].lower()

        # Group recognizable video sequences
        group = re.sub(
            r"(?i)([_-](?:mov|mp4|avi))[-_]\d+(?:_jpg|_png)?$",
            r"\1",
            group
        )

        find(group)

        if digest in hash_groups:
            union(group, hash_groups[digest])
        else:
            hash_groups[digest] = group

        label_path = labels_dir / (
            image_path.stem + ".txt"
        )

        if not label_path.exists():
            stats["missing_labels"] += 1
            continue

        try:

            labels = tuple(sorted(set(
                convert_label(line)
                for line in label_path.read_text().splitlines()
                if line.strip()
            )))

            with Image.open(image_path) as img:
                img.load()

        except (ValueError, OSError, IndexError):

            stats["invalid_records"] += 1
            continue

        if not labels:

            stats["unreviewed_negative"] += 1
            continue

        records.append({
            "image": image_path,
            "labels": labels,
            "hash": digest,
            "group": group,
            "split": split
        })


# Detect conflicting exact duplicates
by_hash = defaultdict(list)

for record in records:
    by_hash[record["hash"]].append(record)

conflicts = {
    digest
    for digest, copies in by_hash.items()
    if len({r["labels"] for r in copies}) > 1
}


# Keep related images out of different splits
rank = {"train": 0, "valid": 1, "test": 2}

group_split = {}

for record in records:

    group = find(record["group"])
    split = record["split"]

    if group not in group_split:
        group_split[group] = split

    elif rank[split] > rank[group_split[group]]:
        group_split[group] = split


clean = defaultdict(list)
seen_hashes = set()

for record in records:

    digest = record["hash"]
    split = record["split"]
    group = find(record["group"])

    if digest in conflicts:
        stats["conflicting_duplicates"] += 1
        continue

    if split != group_split[group]:
        stats["cross_split_exclusions"] += 1
        continue

    if digest in seen_hashes:
        stats["exact_duplicates"] += 1
        continue

    seen_hashes.add(digest)
    clean[split].append(record)


# Verify class coverage
print("\nFinal dataset summary")

for split in SPLITS:

    counts = Counter()

    for record in clean[split]:

        for label in record["labels"]:
            counts[int(label.split()[0])] += 1

    print(f"\n{split}: {len(clean[split])} images")

    for cid, name in enumerate(CLASSES):
        print(f"  {name}: {counts[cid]}")

    missing = [
        name for cid, name in enumerate(CLASSES)
        if counts[cid] == 0
    ]

    if missing:
        raise RuntimeError(
            f"{split} has missing classes: {missing}"
        )


# Export clean dataset
for split in SPLITS:

    images_dir = OUTPUT / split / "images"
    labels_dir = OUTPUT / split / "labels"

    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    for record in clean[split]:

        stem = record["hash"]

        destination = images_dir / (
            stem + record["image"].suffix.lower()
        )

        shutil.copy2(record["image"], destination)

        label_destination = labels_dir / (stem + ".txt")

        label_destination.write_text(
            "\n".join(record["labels"]) + "\n"
        )


# Generate YOLO configuration
data = {
    "path": OUTPUT.as_posix(),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": len(CLASSES),
    "names": CLASSES
}

(OUTPUT / "data.yaml").write_text(
    yaml.safe_dump(data, sort_keys=False)
)

# Preserve dataset attribution
shutil.copy2(
    RAW / "data.yaml",
    OUTPUT / "source_data.yaml"
)

# Preserve source documentation
for source_file in RAW.glob("README*"):
    if source_file.is_file():
        shutil.copy2(source_file, OUTPUT / source_file.name)

print("\nCleaning statistics:")

for name, count in stats.items():
    print(f"{name}: {count}")

print("\nCURRENCY DATASET READY!")
print(OUTPUT / "data.yaml")