"""Verify and prepare the course-specified HaGRID sample using only the stdlib.

Run with the Project 2 Python interpreter. This script does not create dataset
splits or train models. Existing extracted files are preserved: a file is skipped
only if both its length and CRC32 match the verified ZIP entry; otherwise the
script stops without overwriting that file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
import zipfile
import zlib
from collections import Counter
from pathlib import Path, PurePosixPath, PureWindowsPath


EXPECTED_SIZE = 1_009_688_861
EXPECTED_SHA256 = "575efb79315ee0de1415bbbacb0ded975ad156cb7c43b1538f27a91c29134861"
EXPECTED_IMAGES = 31_833
ARCHIVE_DIRECTORY = "hagrid-sample-30k-384p"
SOURCE_URL = (
    "https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/resolve/"
    "40b00da827c57b98efb5bc73f5abf49307c713d4/hagrid-sample-30k-384p.zip"
)
GESTURES = {
    "call", "dislike", "fist", "four", "like", "mute", "ok", "one",
    "palm", "peace", "peace_inverted", "rock", "stop", "stop_inverted",
    "three", "three2", "two_up", "two_up_inverted",
}
RESERVED_WINDOWS_NAMES = {"CON", "PRN", "AUX", "NUL"} | {
    f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10)
}
MANIFEST_FIELDS = [
    "relative_path", "image_id", "gesture", "user_id", "labels_json", "bboxes_json"
]
CHUNK_SIZE = 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def crc32_file(path: Path) -> int:
    checksum = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            checksum = zlib.crc32(chunk, checksum)
    return checksum & 0xFFFFFFFF


def ensure_plain_directory(path: Path) -> None:
    """Do not follow an existing symlink or Windows junction in the target path."""
    for candidate in (path, *path.parents):
        if candidate.is_symlink():
            raise ValueError(f"Refusing symlink in output path: {candidate}")
        if candidate.exists():
            attributes = getattr(candidate.lstat(), "st_file_attributes", 0)
            if attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
                raise ValueError(f"Refusing reparse point in output path: {candidate}")
            if not candidate.is_dir():
                raise ValueError(f"Expected a directory: {candidate}")
    path.mkdir(parents=True, exist_ok=True)


def checked_target(info: zipfile.ZipInfo, raw_root: Path) -> Path:
    name = info.filename
    pure = PurePosixPath(name)
    windows = PureWindowsPath(name)
    if (
        not name or "\x00" in name or "\\" in name
        or pure.is_absolute() or windows.is_absolute() or windows.drive
        or any(part in (".", "..") for part in name.rstrip("/").split("/"))
    ):
        raise ValueError(f"Unsafe ZIP member path: {name!r}")
    for part in pure.parts:
        if (
            ":" in part or part.endswith((".", " "))
            or part.split(".", 1)[0].upper() in RESERVED_WINDOWS_NAMES
        ):
            raise ValueError(f"Unsafe Windows ZIP member path: {name!r}")
    mode = info.external_attr >> 16
    kind = stat.S_IFMT(mode)
    if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
        raise ValueError(f"Refusing symlink or special ZIP entry: {name!r}")
    if bool(info.flag_bits & 1):
        raise ValueError(f"Encrypted ZIP entries are not supported: {name!r}")
    target = raw_root.joinpath(*pure.parts)
    if not target.resolve().is_relative_to(raw_root.resolve()):
        raise ValueError(f"ZIP path escapes data/raw: {name!r}")
    # Check existing descendants as well as raw_root, before any extraction.
    for candidate in (target, *target.parents):
        if candidate == raw_root.parent:
            break
        if candidate.is_symlink():
            raise ValueError(f"Refusing existing symlink: {candidate}")
        if candidate.exists():
            attributes = getattr(candidate.lstat(), "st_file_attributes", 0)
            if attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
                raise ValueError(f"Refusing existing reparse point: {candidate}")
    return target


def verify_and_extract(archive: Path, raw_root: Path) -> dict:
    size = archive.stat().st_size
    if size != EXPECTED_SIZE:
        raise ValueError(f"Archive length mismatch: expected {EXPECTED_SIZE}, got {size}")
    print("Checking archive SHA-256...", flush=True)
    digest = sha256_file(archive)
    if digest != EXPECTED_SHA256:
        raise ValueError(f"Archive SHA-256 mismatch: {digest}")

    ensure_plain_directory(raw_root)
    extracted = skipped = 0
    with zipfile.ZipFile(archive) as bundle:
        infos = bundle.infolist()
        targets = []
        names_seen = set()
        for info in infos:
            target = checked_target(info, raw_root)
            key = str(target).casefold()
            if key in names_seen:
                raise ValueError(f"Duplicate/case-colliding ZIP path: {info.filename!r}")
            names_seen.add(key)
            targets.append((info, target))
        print(f"Checking CRC for {len(infos):,} ZIP entries...", flush=True)
        bad_member = bundle.testzip()
        if bad_member is not None:
            raise ValueError(f"ZIP CRC failed: {bad_member}")
        required_bytes = sum(info.file_size for info in infos if not info.is_dir())
        if shutil.disk_usage(raw_root).free < required_bytes:
            raise ValueError(
                f"Insufficient free space for extraction ({required_bytes:,} bytes required)"
            )
        print("Archive verified. Extracting into data/raw...", flush=True)
        for info, target in targets:
            if info.is_dir():
                ensure_plain_directory(target)
                continue
            ensure_plain_directory(target.parent)
            if target.exists():
                if (
                    target.is_file() and target.stat().st_size == info.file_size
                    and crc32_file(target) == info.CRC
                ):
                    skipped += 1
                    continue
                raise ValueError(
                    f"Existing file differs from verified archive; not overwritten: {target}"
                )
            fd, staging_name = tempfile.mkstemp(prefix=".extract-", dir=target.parent)
            staging = Path(staging_name)
            try:
                with os.fdopen(fd, "wb") as destination, bundle.open(info) as source:
                    shutil.copyfileobj(source, destination, length=CHUNK_SIZE)
                if staging.stat().st_size != info.file_size:
                    raise ValueError(f"Extracted length mismatch: {info.filename}")
                staging.replace(target)
            finally:
                staging.unlink(missing_ok=True)
            extracted += 1
            if extracted % 2000 == 0:
                print(f"Extracted {extracted:,} files; reused {skipped:,} files...", flush=True)
    return {
        "archive_path": str(archive),
        "source_url": SOURCE_URL,
        "size_bytes": size,
        "sha256": digest,
        "crc_check": "passed",
        "zip_entries": len(infos),
        "archive_uncompressed_bytes": required_bytes,
        "newly_extracted_files": extracted,
        "reused_matching_files": skipped,
        "existing_file_policy": "skip only when size and CRC32 match; otherwise fail",
    }


def atomic_json(path: Path, payload: dict) -> None:
    ensure_plain_directory(path.parent)
    fd, staging_name = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    staging = Path(staging_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def build_manifest(root: Path, archive_summary: dict) -> dict:
    dataset = root / "data" / "raw" / ARCHIVE_DIRECTORY
    images_root = dataset / "hagrid_30k"
    annotation_root = dataset / "ann_train_val"
    if not images_root.is_dir() or not annotation_root.is_dir():
        raise ValueError(f"Expected image/annotation directories not found under {dataset}")
    image_directories = sorted(path for path in images_root.iterdir() if path.is_dir())
    found_gestures = {
        path.name.removeprefix("train_val_") for path in image_directories
    }
    if found_gestures != GESTURES:
        raise ValueError(f"Unexpected gesture directories: {sorted(found_gestures)}")
    annotation_files = sorted(annotation_root.glob("*.json"))
    if {path.stem for path in annotation_files} != GESTURES:
        raise ValueError("Expected exactly the 18 gesture annotation JSON files")

    manifest_path = root / "data" / "manifest.csv"
    ensure_plain_directory(manifest_path.parent)
    fd, staging_name = tempfile.mkstemp(prefix=".manifest-", dir=manifest_path.parent)
    staging = Path(staging_name)
    classes = Counter()
    label_counts = Counter()
    users = set()
    image_ids = set()
    per_class_users = {}
    annotation_record_counts = {}
    missing = invalid = duplicates = 0
    errors = []
    rows = 0
    image_count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            for directory in image_directories:
                gesture = directory.name.removeprefix("train_val_")
                annotations = json.loads(
                    (annotation_root / f"{gesture}.json").read_text(encoding="utf-8")
                )
                if not isinstance(annotations, dict):
                    raise ValueError(f"Annotation JSON must be an object: {gesture}")
                annotation_record_counts[gesture] = len(annotations)
                class_users = set()
                images = sorted(directory.glob("*.jpg"))
                classes[gesture] = len(images)
                image_count += len(images)
                for image in images:
                    image_id = image.stem
                    if image_id in image_ids:
                        duplicates += 1
                        if len(errors) < 20:
                            errors.append(f"Duplicate image_id: {image_id}")
                        continue
                    image_ids.add(image_id)
                    record = annotations.get(image_id)
                    if record is None:
                        missing += 1
                        if len(errors) < 20:
                            errors.append(f"Missing annotation: {image.relative_to(root).as_posix()}")
                        continue
                    if not isinstance(record, dict):
                        valid = False
                    else:
                        user = record.get("user_id")
                        labels = record.get("labels")
                        boxes = record.get("bboxes")
                        valid = (
                            isinstance(user, str) and bool(user.strip())
                            and isinstance(labels, list) and bool(labels)
                            and all(isinstance(label, str) and label for label in labels)
                            and isinstance(boxes, list) and len(boxes) == len(labels)
                            and all(
                                isinstance(box, list) and len(box) == 4
                                and all(
                                    isinstance(value, (int, float)) and not isinstance(value, bool)
                                    for value in box
                                )
                                for box in boxes
                            )
                        )
                    if not valid:
                        invalid += 1
                        if len(errors) < 20:
                            errors.append(f"Invalid user_id/labels/bboxes: {gesture}/{image_id}")
                        continue
                    users.add(user)
                    class_users.add(user)
                    label_counts.update(labels)
                    writer.writerow({
                        "relative_path": image.relative_to(root).as_posix(),
                        "image_id": image_id,
                        "gesture": gesture,
                        "user_id": user,
                        "labels_json": json.dumps(labels, separators=(",", ":")),
                        "bboxes_json": json.dumps(boxes, separators=(",", ":")),
                    })
                    rows += 1
                per_class_users[gesture] = len(class_users)
                print(f"Indexed {gesture}: {len(images):,} sample images", flush=True)
        if image_count != EXPECTED_IMAGES:
            errors.append(f"Expected {EXPECTED_IMAGES} images; found {image_count}")
        passed = not errors and missing == invalid == duplicates == 0
        summary = {
            "status": "passed" if passed else "failed",
            "dataset": "HaGRID Sample 30K 384p",
            "dataset_root": str(dataset),
            "manifest_path": str(manifest_path),
            "relative_path_base": str(root),
            "expected_images": EXPECTED_IMAGES,
            "image_count": image_count,
            "manifest_rows": rows,
            "gesture_directory_count": len(classes),
            "images_per_gesture": dict(sorted(classes.items())),
            "unique_users": len(users),
            "users_per_gesture": dict(sorted(per_class_users.items())),
            "hand_label_counts": dict(sorted(label_counts.items())),
            "annotation_records_per_json": dict(sorted(annotation_record_counts.items())),
            "missing_annotations": missing,
            "invalid_annotations": invalid,
            "duplicate_image_ids": duplicates,
            "validation_errors": errors,
            "splits_created": False,
            "notes": [
                "Only actual sample JPG files are indexed; upstream JSON contains additional records.",
                "gesture is the directory category; labels_json may include a second no_gesture hand.",
                "Per-gesture unique user counts may overlap and must not be summed.",
                "No train/validation/test split or training is performed.",
            ],
            "archive_verification": archive_summary,
        }
        atomic_json(root / "reports" / "dataset_summary.json", summary)
        if not passed:
            raise ValueError(
                "Dataset validation failed; see reports/dataset_summary.json. "
                "The existing manifest was not replaced."
            )
        staging.replace(manifest_path)
        return summary
    finally:
        staging.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1],
        help="Project2 root directory (default: inferred from this script)",
    )
    parser.add_argument("--archive", type=Path, help="ZIP path (default: ROOT/downloads/...zip)")
    args = parser.parse_args()
    root = args.root.resolve()
    archive = (
        args.archive.resolve() if args.archive
        else root / "downloads" / "hagrid-sample-30k-384p.zip"
    )
    try:
        print(f"Project root: {root}", flush=True)
        archive_summary = verify_and_extract(archive, root / "data" / "raw")
        summary = build_manifest(root, archive_summary)
        print(
            f"Dataset ready: {summary['image_count']:,} images, "
            f"{summary['unique_users']:,} unique users.\n"
            f"Manifest: {root / 'data' / 'manifest.csv'}\n"
            f"Summary: {root / 'reports' / 'dataset_summary.json'}",
            flush=True,
        )
        return 0
    except (OSError, ValueError, zipfile.BadZipFile, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
