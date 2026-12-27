# VisionAssist

**A GPU-accelerated computer vision and voice assistant prototype for people with visual impairments.**

VisionAssist combines real-time object detection, custom environmental hazard detection, optical character recognition (OCR), Indian banknote denomination recognition and offline voice controls in a Windows desktop application.

> Research and educational prototype. Not a substitute for a cane, guide dog, safe navigation practices or independent currency verification. The system can miss objects, misidentify hazards and banknotes, or announce incorrect directions. It does not authenticate banknotes.

## Features

- General object detection using YOLO11n.
- Custom environmental detector: staircase, pothole, open manhole, pedestrian crossing, elevator, closed door and open door.
- Directional spoken announcements with priority and cooldown logic.
- OCR for reading printed text.
- Six Indian banknote denominations: ₹10, ₹20, ₹50, ₹100, ₹200 and ₹500.
- Currency recognition with confidence, temporal consistency and OCR agreement checks; abstains when uncertain.
- Offline speech commands via Vosk, with keyboard and GUI alternatives.
- Tkinter desktop interface with live camera preview and FPS display.

## Architecture

```mermaid
flowchart TD
    A[Webcam] --> B[Mode controller]
    K[GUI, keyboard or Vosk] --> B
    B --> D[General and custom YOLO11n]
    B --> E[OCR]
    B --> F[Currency YOLO11n]
    F --> G[Temporal and OCR verification]
    D --> H[Priority and announcement logic]
    E --> I[Text results]
    G --> I
    H --> I
    I --> J[Desktop display and speech]
```

## Development and evaluation

Development environment: Windows, Python 3.12.2, NVIDIA GeForce RTX 3050 6 GB Laptop GPU, PyTorch with CUDA and Ultralytics YOLO11n.

The following are recorded held-out test-set results from development runs, not an accuracy guarantee or independent real-world evaluation.

| Model | Test images | Instances | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|---:|---:|
| Environmental detector | 148 | 203 | 82.9% | 81.0% | 85.7% | 61.6% |
| Banknote detector | 95 | 105 | 95.6% | 92.0% | 94.4% | 79.9% |

Environmental per-class test results:

| Class | Instances | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|---:|
| Staircase | 51 | 79.3% | 67.5% | 75.0% | 28.3% |
| Pothole | 18 | 50.2% | 44.4% | 44.8% | 21.9% |
| Open manhole | 67 | 93.6% | 91.0% | 93.2% | 79.4% |
| Pedestrian crossing | 24 | 83.8% | 86.0% | 91.7% | 50.2% |
| Elevator | 24 | 86.6% | 83.3% | 95.5% | 72.0% |
| Closed door | 6 | 100% | 94.7% | 100% | 90.8% |
| Open door | 13 | 87.1% | 100% | 99.4% | 88.7% |

Reported validation inference times were 8.6 ms/image for the environmental model and 11.5 ms/image for the currency model on the development GPU. These are model inference measurements, not end-to-end GUI or speech latency.

## Dataset engineering

The environmental preparation script preserves raw datasets, converts polygon annotations to bounding boxes, validates coordinates and class mappings, rejects questionable labels, handles exact duplicates and groups recognizable source-image/augmentation families before class-aware splitting (target 70/20/10). This reduces leakage risk; it cannot prove all visually similar frames are isolated. The pothole source has ambiguous original labels, and its mapping needs continued visual auditing.

Source exports reported during development:

| Source | Dataset |
|---|---|
| Staircase | [Staircase v1](https://universe.roboflow.com/school-0hlof/staircase-r0u5g/dataset/1) |
| Pothole | [Pothole Detection v3](https://universe.roboflow.com/noor-mtiti/pothole-detection-5c180/dataset/3) |
| Open manhole | [Open Manholes v10](https://universe.roboflow.com/aibased-solution-for-realtime-detection-of-road-anomalies-d6eay/open-manholes/dataset/10) |
| Crossing | [Zebra Crossing v9](https://universe.roboflow.com/project-5wrkt/zebra-crossing-inwkp/dataset/9) |
| Elevator | [Elevator v1](https://universe.roboflow.com/deep-ksl1a/elevator-hzje5/dataset/1) |
| Doors | [Closed or Open Door v2](https://universe.roboflow.com/esenyas-tl7v7/closed-or-open-door/dataset/2) |
| Currency | [Indian Currency Notes v3](https://universe.roboflow.com/pesuio/indian-currency-notes-uezrx/dataset/3) |

The exports reported CC BY 4.0 in their metadata. Confirm original attribution, license terms and any underlying image rights before reuse or redistribution. Raw datasets, model weights and speech model assets are deliberately excluded from this source-only package.

## Local setup

### Prerequisites

- Windows with Python 3.12, Tkinter, an NVIDIA CUDA-capable GPU and a functioning webcam.
- A microphone for optional voice commands.
- Python environments, libraries and compatible CUDA drivers/PyTorch build.

From the project directory in Windows CMD:

```cmd
python -m venv venv
venv\Scripts\activate
```

Install a CUDA-enabled PyTorch build compatible with your GPU and driver (see [PyTorch installation](https://pytorch.org/get-started/locally/)). Review the development dependency snapshot in `requirements.txt`, if included, before installing. It may need adjustment for a different operating system or CUDA build. Check that only the GUI-enabled OpenCV distribution is installed; conflicting headless OpenCV installations may prevent previews.

Verify CUDA:

```cmd
python -c "import torch; print(torch.cuda.is_available())"
```

Required model layout (obtain or train these separately through authorized sources):

```text
VisionAssist/
  visionassist_app.py
  voice.py
  priority.py
  Launch_VisionAssist.bat
  yolo11n.pt
  models/
    visionassist_custom.pt
    currency.pt
    vosk-model-small-en-in-0.4/  (optional voice commands)
  training/
    prepare_dataset.py
```

Run:

```cmd
python visionassist_app.py
```

Select Start camera. Use D (detect), R (read text), C (identify currency), Q (stop camera). Voice commands include “Vision detect objects”, “Vision read text” and “Vision identify currency”.

This source-only repository is not a self-contained installer. Model weights, datasets and environment dependencies must be supplied separately. No clean-machine installation has been independently verified.

## Rebuilding the environmental dataset

Place the six Roboflow exports in `datasets/raw/`, each under its corresponding source directory: `staircase`, `pothole`, `open_manhole`, `pedestrian_crossing`, `elevator`, and `closed_door`.

```cmd
python training\prepare_dataset.py --name visionassist_v1
```

The script refuses to overwrite an existing processed version. The prepared dataset YAML can be used for YOLO11n training; retain an independent test set and report test metrics without tuning on it.

## Known limitations and future work

- Pothole and staircase detection need improved recall/localization, more diverse training data and independent testing.
- The small closed-door test set limits confidence in the apparent high performance.
- ₹500 recognition can fail or be confused with ₹50. The verification gate can also reject valid notes.
- Lighting, camera orientation, occlusion, speech noise and unseen environments affect reliability.
- No distance estimation, safe route guidance or banknote authenticity detection is provided.
- Screen-reader usability and real-world testing with target users remain to be validated.
- End-to-end FPS, announcement latency and long-running stability need further measurement.
- Dependency snapshot, data/model provenance and redistribution terms should be reviewed before a public release.

## Author

Avani Chaudhary — B.Tech Electronics and Computers, Manipal Institute of Technology, Bengaluru.
