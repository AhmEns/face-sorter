"""
Core face-matching engine used by both the CLI (main.py) and the GUI (gui.py).

Given a folder of photos and a single reference photo of a target person,
scans every photo with DeepFace, detects any face(s) present, and copies
(or moves) the files whose face matches the reference into an output
folder. All processing happens locally -- no image or embedding ever
leaves the machine.
"""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

logger = logging.getLogger("face_sorter")

DEFAULT_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Callback signature: (index, total, filename, status) -> None
# status is one of: "matched", "unmatched", "error"
ProgressCallback = Callable[[int, int, str, str], None]


class FaceSorterError(Exception):
    """Raised for configuration/setup problems (missing paths, bad reference photo, etc.)."""


@dataclass
class SortResult:
    total: int = 0
    matched: int = 0
    errors: int = 0
    matched_files: list = field(default_factory=list)
    error_files: list = field(default_factory=list)


def setup_logging(verbose: bool = False, log_file: Optional[str] = None) -> None:
    """Configure the module-level logger for console (and optionally file) output."""
    level = logging.DEBUG if verbose else logging.INFO
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)


def find_photo_files(source: Path, extensions: Iterable[str] = DEFAULT_EXTENSIONS) -> list[Path]:
    """Return all image files directly inside `source` matching the given extensions."""
    exts = tuple(e.lower() for e in extensions)
    return sorted(
        p for p in source.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )


def prepare_reference_db(target_face: Path, db_path: Optional[Path], rebuild_db: bool) -> Path:
    """
    Resolve the DeepFace "database" folder that holds the reference photo.

    DeepFace.find() builds/caches face embeddings for every image inside
    `db_path`. By default we use the reference photo's own parent folder,
    matching the behaviour of the original script. Callers can point
    `db_path` elsewhere for an isolated, single-purpose folder.
    """
    if not target_face.is_file():
        raise FaceSorterError(f"Reference (target) face image not found: {target_face}")

    resolved_db_path = db_path if db_path is not None else target_face.parent
    resolved_db_path.mkdir(parents=True, exist_ok=True)

    if rebuild_db:
        removed = 0
        for cache_file in resolved_db_path.glob("ds_*.pkl"):
            cache_file.unlink(missing_ok=True)
            removed += 1
        if removed:
            logger.debug("Removed %d cached embedding file(s) from %s", removed, resolved_db_path)

    return resolved_db_path


def _is_match(find_results, target_stem: str) -> bool:
    """
    Inspect DeepFace.find() output and decide whether the reference identity
    (matched by filename stem, extension-agnostic) appears among the results.
    """
    # Some DeepFace versions return a single DataFrame instead of a list.
    dataframes = find_results if isinstance(find_results, list) else [find_results]

    for df in dataframes:
        if df is None or df.empty or "identity" not in df.columns:
            continue
        for identity in df["identity"]:
            if Path(identity).stem == target_stem:
                return True
    return False


def sort_photos(
    source: str | Path,
    target_face: str | Path,
    output: str | Path,
    threshold: float = 0.40,
    model_name: str = "Facenet512",
    detector_backend: str = "opencv",
    distance_metric: str = "cosine",
    extensions: Iterable[str] = DEFAULT_EXTENSIONS,
    db_path: Optional[str | Path] = None,
    rebuild_db: bool = False,
    move: bool = False,
    dry_run: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
    use_tqdm: bool = True,
) -> SortResult:
    """
    Scan every photo in `source`, compare it against `target_face`, and
    copy (or move) matches into `output`. Returns a SortResult summary.

    Raises FaceSorterError for setup problems (bad paths, missing reference
    photo). Per-photo failures are logged and counted, not raised.
    """
    from deepface import DeepFace  # imported lazily: heavy, and not needed for --help/arg errors

    source_path = Path(source)
    output_path = Path(output)
    target_face_path = Path(target_face)

    if not source_path.is_dir():
        raise FaceSorterError(f"Source folder not found: {source_path}")

    resolved_db_path = prepare_reference_db(
        target_face_path,
        Path(db_path) if db_path else None,
        rebuild_db,
    )
    target_stem = target_face_path.stem

    if not dry_run:
        output_path.mkdir(parents=True, exist_ok=True)

    photo_files = find_photo_files(source_path, extensions)
    result = SortResult(total=len(photo_files))

    logger.info(
        "Scanning %d photo(s) from '%s' with %s (threshold=%.2f, detector=%s)",
        result.total, source_path, model_name, threshold, detector_backend,
    )

    iterable = enumerate(photo_files, 1)
    progress_bar = None
    if use_tqdm:
        from tqdm import tqdm
        progress_bar = tqdm(total=result.total, unit="photo", desc="Sorting")

    try:
        for i, photo_path in iterable:
            status = "error"
            try:
                matches = DeepFace.find(
                    img_path=str(photo_path),
                    db_path=str(resolved_db_path),
                    model_name=model_name,
                    detector_backend=detector_backend,
                    distance_metric=distance_metric,
                    threshold=threshold,
                    enforce_detection=False,
                    silent=True,
                )

                if _is_match(matches, target_stem):
                    status = "matched"
                    result.matched += 1
                    result.matched_files.append(str(photo_path))
                    if not dry_run:
                        destination = output_path / photo_path.name
                        if move:
                            shutil.move(str(photo_path), str(destination))
                        else:
                            shutil.copy2(str(photo_path), str(destination))
                    logger.debug("[%d/%d] MATCH -> %s", i, result.total, photo_path.name)
                else:
                    status = "unmatched"
                    logger.debug("[%d/%d] no match -> %s", i, result.total, photo_path.name)

            except Exception as exc:  # noqa: BLE001 - one bad photo must not abort the whole batch
                status = "error"
                result.errors += 1
                result.error_files.append(str(photo_path))
                logger.warning("[%d/%d] Failed to process '%s': %s", i, result.total, photo_path.name, exc)

            finally:
                if progress_bar is not None:
                    progress_bar.set_postfix(matched=result.matched, errors=result.errors)
                    progress_bar.update(1)
                if progress_callback is not None:
                    progress_callback(i, result.total, photo_path.name, status)
    finally:
        if progress_bar is not None:
            progress_bar.close()

    logger.info(
        "Done. %d/%d photo(s) matched (%d error(s)). Output: %s",
        result.matched, result.total, result.errors, output_path,
    )
    return result
