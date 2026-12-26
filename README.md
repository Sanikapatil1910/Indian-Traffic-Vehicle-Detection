# Indian Traffic Vehicle Detection System

A web app that detects vehicles and people in road images with a **pretrained YOLOv8n** model.
Flask serves both the REST API and a plain HTML/CSS/JavaScript dashboard.

> **Scope:** "Indian Traffic" describes the intended use. The model was **not** trained or
> fine-tuned by this project, and its accuracy on Indian traffic has **not been evaluated**.

## Features
- Drag-and-drop or browse upload, with an adjustable confidence threshold
- Bounding boxes with class labels and confidence scores
- Original and detected images side by side, with download (JPEG)
- Per-class counts, total objects and vehicles, average/highest/lowest confidence, inference time
- Validation of file type, size (10 MB), resolution (40 MP) and threshold, with readable errors
- Responsive layout for desktop and mobile

## Setup (VS Code)
Requirements: Python 3.10 to 3.12 recommended. No GPU needed.

1. Unzip, then **File > Open Folder** and choose `indian-traffic-detection`.
2. Open a terminal (**Terminal > New Terminal**) and create a virtual environment.

Windows (PowerShell):

    py -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python backend/app.py

macOS / Linux:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python backend/app.py

3. Open http://127.0.0.1:5000. Stop the server with Ctrl+C.

The first install downloads PyTorch, which is large. The weights are already in
`backend/models/`. You can also press F5 to run (needs the Python extension, with `.venv`
selected through **Python: Select Interpreter**).

### Troubleshooting
| Problem | Fix |
|---|---|
| PowerShell blocks activation | `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| Port 5000 busy (common on macOS) | PowerShell: `$env:PORT=8000; python backend/app.py`. macOS/Linux: `PORT=8000 python backend/app.py` |
| `No module named ...` | Activate `.venv`, then reinstall requirements |
| Torch fails to install | Use 64-bit Python 3.12 |

## Tests

    python -m pytest -v

The last test runs the model through Ultralytics. It is skipped if Ultralytics is not
installed, so check that it shows PASSED, not SKIPPED. It uses a blank image, so it checks
that the pipeline runs, not that detections are correct.

## Model
| Item | Detail |
|---|---|
| Model | YOLOv8n (Ultralytics), official `yolov8n.pt` release v8.3.0 |
| Size | About 3.2 M parameters |
| Input | 640 px (letterboxed) |
| NMS IoU | 0.45 |
| Default confidence | 0.25 |
| Published accuracy | mAP50-95 of 37.3 on COCO val2017 (Ultralytics' figure for all 80 classes, not measured here) |

## Dataset
The weights were trained on **COCO** (train2017, about 118,000 images, 80 classes).
COCO is a general-purpose dataset, not a traffic or India-specific one.
This project does no training and includes no dataset.

## Supported classes
| Shown as | COCO class (id) |
|---|---|
| Pedestrian | person (0) |
| Bicycle | bicycle (1) |
| Car | car (2) |
| Motorcycle | motorcycle (3) |
| Bus | bus (5) |
| Truck | truck (7) |

"Total vehicles" is every detection except pedestrians.

## Limitations
- **No auto-rickshaw class.** Autos may be missed or labelled as another vehicle. E-rickshaws,
  tempos, tractors and carts are not supported either.
- **"Pedestrian" means any person**, including riders, passengers and drivers.
- Dense, occluded or distant traffic can cause missed or merged boxes, especially small two-wheelers.
- Night, rain, glare, haze and motion blur are likely to reduce accuracy.
- Confidence scores are not calibrated probabilities, and average confidence is **not accuracy**.
- Single images only: no video, tracking or counting over time.
- Runs on Flask's built-in server, for local use only.

## Possible future work
Fine-tune and evaluate on Indian data. One candidate is
[UVH-26](https://huggingface.co/datasets/iisc-aim/UVH-26) from AIM @ IISc: Bengaluru CCTV frames
with 14 vehicle classes, including three-wheelers (CC BY 4.0). Then report per-class precision,
recall and mAP on a held-out split against this COCO baseline, using a shared class mapping.

## API
- `GET /api/health`
- `POST /api/detect`: multipart form with `image` and optional `confidence` (0.05 to 0.95).
  Returns the annotated image (data URL), detections and summary. Errors are `{"error": "..."}`.

## Structure

    backend/    app.py (server), detector.py (inference), config.py, models/yolov8n.pt
    frontend/   index.html, css/style.css, js/app.js
    tests/      test_app.py

Uploads are processed in memory and not saved by the app.

## Licence note
Ultralytics YOLOv8 and its weights are licensed under AGPL-3.0 (commercial licences are
available from Ultralytics). Check this before reusing or distributing the project.
