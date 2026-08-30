#!/usr/bin/env python3
"""
Face Sorter -- CLI entry point.

Sorts a folder of photos by finding the ones that contain a given person's
face, using local face-recognition models (DeepFace). Runs entirely
offline: no photo or embedding is ever uploaded anywhere.

Example:
    python main.py --source ./all_photos --target-face ./reference.jpg --output ./matched
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sorter import DEFAULT_EXTENSIONS, FaceSorterError, setup_logging, sort_photos, logger

SUPPORTED_MODELS = [
    "VGG-Face", "Facenet", "Facenet512", "OpenFace", "DeepFace",
    "DeepID", "ArcFace", "Dlib", "SFace", "GhostFaceNet",
]
SUPPORTED_DETECTORS = [
    "opencv", "ssd", "dlib", "mtcnn", "retinaface", "mediapipe", "yolov8", "yunet", "fastmtcnn",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Sort a folder of photos by matching faces against a reference photo, 100% offline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source", required=True, type=str,
        help="Folder containing the photos to scan.",
    )
    parser.add_argument(
        "--target-face", required=True, type=str,
        help="Path to a reference photo of the person to find (a single clear face).",
    )
    parser.add_argument(
        "--output", type=str, default="matched_photos",
        help="Folder where matching photos will be copied (or moved).",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.40,
        help="Similarity distance threshold. Lower = stricter match. 0.40 is a good default for Facenet512/cosine.",
    )
    parser.add_argument(
        "--model", type=str, default="Facenet512", choices=SUPPORTED_MODELS, metavar="MODEL",
        help=f"Face recognition model to use. Choices: {', '.join(SUPPORTED_MODELS)}.",
    )
    parser.add_argument(
        "--detector-backend", type=str, default="opencv", choices=SUPPORTED_DETECTORS, metavar="DETECTOR",
        help=f"Face detector backend. Choices: {', '.join(SUPPORTED_DETECTORS)}.",
    )
    parser.add_argument(
        "--distance-metric", type=str, default="cosine", choices=["cosine", "euclidean", "euclidean_l2"],
        help="Distance metric used to compare face embeddings.",
    )
    parser.add_argument(
        "--extensions", type=str, default=",".join(DEFAULT_EXTENSIONS),
        help="Comma-separated list of file extensions to scan.",
    )
    parser.add_argument(
        "--db-path", type=str, default=None,
        help="Folder DeepFace uses to build/cache the reference embedding database. "
             "Defaults to the target photo's own folder.",
    )
    parser.add_argument(
        "--rebuild-db", action="store_true",
        help="Delete any cached DeepFace embedding (.pkl) files before running, forcing a rebuild. "
             "Use this after replacing the reference photo.",
    )
    parser.add_argument(
        "--move", action="store_true",
        help="Move matched files instead of copying them.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Scan and report matches without copying/moving any files.",
    )
    parser.add_argument(
        "--no-progress", action="store_true",
        help="Disable the tqdm progress bar (useful for piping output to a log file).",
    )
    parser.add_argument(
        "--log-file", type=str, default=None,
        help="Optional path to also write logs to a file.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable debug-level logging (per-file match/no-match details).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(verbose=args.verbose, log_file=args.log_file)

    extensions = tuple(e.strip() if e.strip().startswith(".") else f".{e.strip()}"
                        for e in args.extensions.split(",") if e.strip())

    try:
        result = sort_photos(
            source=args.source,
            target_face=args.target_face,
            output=args.output,
            threshold=args.threshold,
            model_name=args.model,
            detector_backend=args.detector_backend,
            distance_metric=args.distance_metric,
            extensions=extensions,
            db_path=args.db_path,
            rebuild_db=args.rebuild_db,
            move=args.move,
            dry_run=args.dry_run,
            use_tqdm=not args.no_progress,
        )
    except FaceSorterError as exc:
        logger.error(str(exc))
        return 1
    except ImportError as exc:
        logger.error("Missing dependency: %s. Did you run `pip install -r requirements.txt`?", exc)
        return 1
    except KeyboardInterrupt:
        logger.warning("Interrupted by user.")
        return 130

    if result.errors:
        logger.warning("%d photo(s) failed to process -- see log for details.", result.errors)

    return 0


if __name__ == "__main__":
    sys.exit(main())
