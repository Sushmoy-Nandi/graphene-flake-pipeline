"""Download and verify the Zenodo 2DMatGMM Graphene Optical Microscopy dataset.

Dataset reference:
    Zenodo record 8042835 (DOI: 10.5281/zenodo.8042835), MIT License.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
from tqdm import tqdm

ZENODO_RECORD_ID = "8042835"
DATASET_FILENAME = "Graphene_Dataset.zip"
ZENODO_URL = (
    f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}/files/"
    f"{DATASET_FILENAME}/content"
)
DEFAULT_OUTPUT_DIR = Path("data/raw/graphene")
EXPECTED_SUBDIRS = (
    "train_images",
    "train_semantic_masks",
    "test_images",
    "test_semantic_masks",
    "annotations",
)
CHUNK_SIZE = 1024 * 1024  # 1 MiB
REQUEST_TIMEOUT_SEC = 60
EXTRACT_MARKER = ".extract_complete"
EXTRACT_IN_PROGRESS_MARKER = ".extract_in_progress"


def _count_files(directory: Path) -> int:
    """Count regular files recursively under `directory`."""
    return sum(1 for p in directory.rglob("*") if p.is_file())


def is_dataset_extracted(output_dir: Path, *, require_marker: bool = False) -> bool:
    """Return True if all expected dataset folders are present, non-empty, and paired."""
    if not output_dir.is_dir():
        return False

    if (output_dir / EXTRACT_IN_PROGRESS_MARKER).exists():
        return False

    if require_marker and not (output_dir / EXTRACT_MARKER).is_file():
        return False

    counts: dict[str, int] = {}
    for name in EXPECTED_SUBDIRS:
        subdir = output_dir / name
        if not subdir.is_dir():
            return False
        file_count = _count_files(subdir)
        if file_count == 0:
            return False
        counts[name] = file_count

    if counts["train_images"] != counts["train_semantic_masks"]:
        return False
    if counts["test_images"] != counts["test_semantic_masks"]:
        return False

    return True


def download_archive(url: str, dest_path: Path) -> Path:
    """Stream-download a file via a `.part` temp file with Content-Length verification."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(f"{dest_path.name}.part")

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "graphene-flake-pipeline/0.1 (Python urllib)"},
    )

    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as response:
            content_length_hdr = response.headers.get("Content-Length")
            expected_bytes = int(content_length_hdr) if content_length_hdr else None

            bytes_written = 0
            with (
                open(part_path, "wb") as out_file,
                tqdm(
                    total=expected_bytes,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=f"Downloading {dest_path.name}",
                ) as pbar,
            ):
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    out_file.write(chunk)
                    bytes_written += len(chunk)
                    pbar.update(len(chunk))

        if expected_bytes is not None and bytes_written != expected_bytes:
            raise RuntimeError(
                f"Download size mismatch: received {bytes_written:,} bytes, "
                f"expected {expected_bytes:,} bytes."
            )

        if not zipfile.is_zipfile(part_path):
            raise RuntimeError(
                f"Downloaded file is not a valid ZIP archive: {part_path}"
            )

        part_path.replace(dest_path)
        return dest_path

    except BaseException:
        if part_path.exists():
            part_path.unlink()
        raise


def _parse_safe_parts(member_name: str) -> tuple[str, ...]:
    """Validate an archive entry path against zip-slip and return clean POSIX parts."""
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or ":" in normalized:
        raise ValueError(f"Unsafe absolute or drive-prefixed path in zip: {member_name!r}")

    parts = tuple(p for p in PurePosixPath(normalized).parts if p not in ("", "."))
    if any(p == ".." for p in parts):
        raise ValueError(f"Unsafe path traversal entry in zip: {member_name!r}")
    return parts


def _detect_strip_depth(entries: list[tuple[zipfile.ZipInfo, tuple[str, ...]]]) -> int:
    """Detect redundant single top-level wrapper directories to avoid double nesting."""
    depth = 0
    while True:
        remaining = [
            (info, parts[depth:])
            for info, parts in entries
            if len(parts) > depth
        ]
        if not remaining:
            break

        top_names = {parts[0] for _, parts in remaining}
        if len(top_names) != 1:
            break

        sole_root = next(iter(top_names))
        if sole_root in EXPECTED_SUBDIRS:
            break

        # Only strip if every entry with length 1 at this level is the wrapper dir itself.
        if any(len(parts) == 1 and not info.is_dir() for info, parts in remaining):
            break

        depth += 1
    return depth


def extract_archive(zip_path: Path, output_dir: Path, force: bool = False) -> None:
    """Safely extract the dataset zip into `output_dir` without double nesting."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_root = output_dir.resolve()
    marker_path = output_dir / EXTRACT_MARKER
    in_progress_path = output_dir / EXTRACT_IN_PROGRESS_MARKER

    # Invalidate any prior completion marker before modifying extracted files.
    marker_path.unlink(missing_ok=True)
    in_progress_path.write_text("extracting\n", encoding="utf-8")

    if force:
        for subdir_name in EXPECTED_SUBDIRS:
            target = output_dir / subdir_name
            if target.exists():
                shutil.rmtree(target)

    with zipfile.ZipFile(zip_path, "r") as zf:
        valid_entries: list[tuple[zipfile.ZipInfo, tuple[str, ...]]] = []
        for info in zf.infolist():
            parts = _parse_safe_parts(info.filename)
            if not parts or parts[0] == "__MACOSX" or parts[-1] == ".DS_Store":
                continue
            valid_entries.append((info, parts))

        strip_depth = _detect_strip_depth(valid_entries)
        if strip_depth > 0:
            sample_parts = next(
                (parts for _, parts in valid_entries if len(parts) >= strip_depth),
                valid_entries[0][1],
            )
            stripped_prefix = "/".join(sample_parts[:strip_depth])
            print(f"Normalizing archive layout: stripping wrapper prefix '{stripped_prefix}/'")

        file_entries = [
            (info, parts[strip_depth:])
            for info, parts in valid_entries
            if len(parts) > strip_depth
        ]

        with tqdm(total=len(file_entries), unit="entry", desc="Extracting archive") as pbar:
            for info, rel_parts in file_entries:
                target_path = (output_dir / Path(*rel_parts)).resolve()
                if target_path != output_root and not target_path.is_relative_to(output_root):
                    raise ValueError(
                        f"Zip entry escapes target directory: {info.filename!r}"
                    )

                if info.is_dir():
                    target_path.mkdir(parents=True, exist_ok=True)
                else:
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, open(target_path, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=CHUNK_SIZE)
                pbar.update(1)

    in_progress_path.unlink(missing_ok=True)
    if is_dataset_extracted(output_dir):
        marker_path.write_text(f"zenodo_record={ZENODO_RECORD_ID}\n", encoding="utf-8")


def _find_matching_image(image_dir: Path, stem: str) -> Path | None:
    """Find an image in `image_dir` matching a mask's filename stem."""
    if not image_dir.is_dir():
        return None
    for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"):
        candidate = image_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    matches = sorted(image_dir.glob(f"{stem}.*"))
    return matches[0] if matches else None


def print_integrity_summary(output_dir: Path, num_sample_masks: int = 5) -> None:
    """Print dataset layout, file counts, and sample training mask verification."""
    print("\n=== Dataset Integrity Summary ===")
    print(f"Dataset root: {output_dir.resolve()}")

    top_level = sorted(p.name for p in output_dir.iterdir() if not p.name.startswith("."))
    print(f"Top-level entries: {top_level}")

    print("\nSubdirectory counts:")
    for subdir_name in EXPECTED_SUBDIRS:
        subdir = output_dir / subdir_name
        if not subdir.is_dir():
            print(f"  {subdir_name:22s}: MISSING")
            continue
        files = [p for p in subdir.rglob("*") if p.is_file()]
        ext_counts = Counter(p.suffix.lower() for p in files)
        ext_summary = ", ".join(f"{ext}:{cnt}" for ext, cnt in sorted(ext_counts.items()))
        print(f"  {subdir_name:22s}: {len(files):5d} files ({ext_summary or 'empty'})")

    mask_dir = output_dir / "train_semantic_masks"
    image_dir = output_dir / "train_images"
    if not mask_dir.is_dir():
        print("\nSkipping mask inspection: train_semantic_masks directory not found.")
        return

    mask_files = sorted(p for p in mask_dir.iterdir() if p.is_file())
    if not mask_files:
        print("\nSkipping mask inspection: train_semantic_masks is empty.")
        return

    sample_count = min(num_sample_masks, len(mask_files))
    indices = np.linspace(0, len(mask_files) - 1, num=sample_count, dtype=int)
    sampled_masks = [mask_files[i] for i in indices]

    print(f"\nSample training mask inspection ({sample_count} evenly spaced masks):")
    aggregate_values: set[int] = set()
    for mask_path in sampled_masks:
        with Image.open(mask_path) as mask_img:
            mask_mode = mask_img.mode
            mask_arr = np.asarray(mask_img)

        unique_vals = [int(v) for v in np.unique(mask_arr)]
        aggregate_values.update(unique_vals)

        img_path = _find_matching_image(image_dir, mask_path.stem)
        if img_path is not None:
            with Image.open(img_path) as rgb_img:
                img_info = f"{img_path.name} ({rgb_img.size[0]}x{rgb_img.size[1]}, mode={rgb_img.mode})"
        else:
            img_info = "no matching image found"

        print(
            f"  {mask_path.name}: shape={mask_arr.shape}, dtype={mask_arr.dtype}, "
            f"mode={mask_mode}, unique={unique_vals} | image: {img_info}"
        )

    print(f"Aggregate unique pixel values across sampled masks: {sorted(aggregate_values)}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download and extract the Zenodo 2DMatGMM Graphene Optical Microscopy "
            "dataset (record 8042835)."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Target directory for extracted dataset (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if dataset files already exist.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep Graphene_Dataset.zip after extraction (deleted by default to save space).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir: Path = args.output_dir
    zip_path = output_dir / DATASET_FILENAME

    if not args.force and is_dataset_extracted(output_dir):
        print(f"Dataset already extracted at '{output_dir}'. Use --force to re-download.")
        print_integrity_summary(output_dir)
        return 0

    if args.force or not (zip_path.is_file() and zipfile.is_zipfile(zip_path)):
        print(f"Fetching {DATASET_FILENAME} from Zenodo record {ZENODO_RECORD_ID}...")
        try:
            download_archive(ZENODO_URL, zip_path)
        except (urllib.error.URLError, TimeoutError) as exc:
            print(
                f"Error: failed to download {DATASET_FILENAME} from {ZENODO_URL}: {exc}",
                file=sys.stderr,
            )
            return 1
    else:
        print(f"Using existing verified archive: {zip_path}")

    extract_archive(zip_path, output_dir, force=args.force)

    if not is_dataset_extracted(output_dir, require_marker=True):
        print(
            f"Error: extracted dataset under '{output_dir}' failed integrity validation. "
            f"Retaining archive '{zip_path}'.",
            file=sys.stderr,
        )
        return 1

    if not args.keep_zip and zip_path.exists():
        zip_path.unlink()
        print(f"Removed archive '{zip_path}' after verified extraction (pass --keep-zip to retain).")

    print_integrity_summary(output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
