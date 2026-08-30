# Face Sorter

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![Powered by DeepFace](https://img.shields.io/badge/powered%20by-DeepFace-informational.svg)](https://github.com/serengil/deepface)
[![Offline](https://img.shields.io/badge/network-100%25%20offline-success.svg)](#privacy-first--100-offline)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

**Face Sorter** automatically sorts a folder of photos by finding every picture that contains a specific person's face — using local, open-source face recognition. Point it at a folder and one reference photo, and it copies the matches into their own folder. Available as a CLI and as a desktop GUI.

---

## Privacy-First / 100% Offline

Face Sorter never uploads a single byte of your photos anywhere.

- **No cloud APIs, no network calls.** All face detection and recognition runs locally through [DeepFace](https://github.com/serengil/deepface) and its bundled open-source models.
- **No telemetry.** The tool doesn't phone home, doesn't collect usage data, and doesn't require an account or API key.
- **Your photos stay on your disk.** Reference photos, source photos, and cached face embeddings (`.pkl` files) never leave the machine you run this on — see [`.gitignore`](.gitignore), which is deliberately configured to keep them out of version control too.
- **Fully auditable.** It's a small, dependency-transparent Python codebase — read [`sorter.py`](sorter.py) end to end in a few minutes.

This makes it suitable for sorting sensitive personal photo libraries (family archives, event photography, personal backups) without trusting a third-party service with your images.

---

## How It Works

1. You provide a **reference photo** of the person you want to find (one clear face).
2. Face Sorter scans every photo in your **source folder**, detects the face(s) in each one, and compares their embeddings against the reference face using a chosen recognition model (default: `Facenet512`).
3. Any photo whose distance to the reference face falls under the **threshold** is copied (or moved) into the **output folder**.

Embeddings for the reference photo are cached by DeepFace as a `.pkl` file next to it, so repeated runs against the same reference photo are fast.

---

## Installation

Requires **Python 3.9+**.

```bash
git clone https://github.com/<your-username>/face-sorter.git
cd face-sorter

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> **Note:** the first run downloads the chosen recognition model's pretrained weights (a few hundred MB) from DeepFace's model repository. This happens once and is cached locally; after that, everything runs offline.

---

## CLI Usage

```bash
python main.py --source ./all_photos --target-face ./reference.jpg --output ./matched_photos
```

### Common options

| Flag | Default | Description |
|---|---|---|
| `--source` | *(required)* | Folder containing the photos to scan. |
| `--target-face` | *(required)* | Path to a reference photo of the person to find. |
| `--output` | `matched_photos` | Folder where matching photos are copied. |
| `--threshold` | `0.40` | Match distance threshold. Lower = stricter. Raise to `0.45–0.50` if matches are being missed. |
| `--model` | `Facenet512` | Recognition model (`Facenet512`, `Facenet`, `VGG-Face`, `ArcFace`, `SFace`, ...). |
| `--detector-backend` | `opencv` | Face detector backend (`opencv`, `retinaface`, `mtcnn`, `mediapipe`, `yolov8`, ...). |
| `--distance-metric` | `cosine` | Distance metric (`cosine`, `euclidean`, `euclidean_l2`). |
| `--extensions` | `.jpg,.jpeg,.png,.bmp,.webp` | Comma-separated file extensions to scan. |
| `--db-path` | *(reference photo's folder)* | Folder DeepFace uses to build/cache the reference embedding database. |
| `--rebuild-db` | off | Delete cached `.pkl` embeddings before running (use after replacing the reference photo). |
| `--move` | off | Move matched files instead of copying them. |
| `--dry-run` | off | Report matches without copying/moving anything. |
| `--no-progress` | off | Disable the `tqdm` progress bar. |
| `--log-file PATH` | *(none)* | Also write logs to a file. |
| `-v`, `--verbose` | off | Log per-file match/no-match details. |

### Example: stricter matching, moving files, with a log file

```bash
python main.py \
  --source ./all_photos \
  --target-face ./reference.jpg \
  --output ./matched_photos \
  --threshold 0.35 \
  --model Facenet512 \
  --move \
  --log-file sort.log \
  --verbose
```

---

## GUI Usage

A lightweight desktop interface built with [`customtkinter`](https://github.com/TomSchimansky/CustomTkinter):

```bash
python gui.py
```

1. **Browse** to select the source folder, reference photo, and output folder.
2. Adjust the **match threshold** slider (lower = stricter matching).
3. Pick a **model** and **detector** from the dropdowns, and optionally enable **Move instead of copy**.
4. Click **Start Sorting** and watch live progress, a running log, and a final summary.

The GUI reuses the exact same matching engine as the CLI (`sorter.py`), so results are identical either way.

---

## Configuration Notes

- **Choosing a threshold:** `0.40` (cosine distance, `Facenet512`) is a solid default. If you're missing obvious matches, try `0.45`; if you're getting false positives, try `0.30–0.35`.
- **Reference photo quality matters more than the model:** use a well-lit, front-facing, single-face photo as your reference for best accuracy.
- **Detector backend tradeoffs:** `opencv` is fastest and has no extra dependencies; `retinaface` and `mtcnn` are more accurate on difficult angles/lighting but slower.
- **Changing the reference photo:** pass `--rebuild-db` once after replacing `--target-face`, so DeepFace regenerates its cached embedding instead of reusing a stale one.
- **Large photo libraries:** the first pass through a big library can take a while since every photo runs through face detection. Progress is shown live via `tqdm` (CLI) or the progress bar (GUI).

---

## Project Structure

```
.
├── main.py            # CLI entry point (argparse)
├── gui.py              # Desktop GUI (customtkinter)
├── sorter.py           # Shared face-matching engine used by both
├── requirements.txt
├── .gitignore          # Keeps photos, caches, and venvs out of git
├── LICENSE
└── README.md
```

---

## License

Released under the [MIT License](LICENSE).
