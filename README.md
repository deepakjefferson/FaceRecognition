# Face Recognition Project

Deep learning–based face recognition from CCTV (RTSP) or webcam feeds using RetinaFace + ArcFace via InsightFace. The system operates entirely from the terminal with an optional OpenCV display window for debugging.

## Project Structure

```
face_recognition_project/
├── config.py
├── dataset/
│   └── PersonName/
│       ├── img1.jpg
│       └── img2.jpg
├── embeddings/
│   └── embeddings.pkl
├── recognize.py
├── requirements.txt
├── train.py
└── utils/
    ├── detector.py
    ├── embedder.py
    ├── helpers.py
    └── matcher.py
```

## Installation

```bash
cd /home/deepak/Documents/FR/face_recognition_project
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

GPU acceleration is enabled automatically when CUDA execution providers are available. Otherwise the system runs on CPU.

## Preparing the Dataset

1. Create a folder under `dataset/` for each person, e.g. `dataset/Jeffy/`.
2. Place 5–10 high-quality, front-facing images in each folder. Use 1080p resolution when possible and avoid strong backlighting.

## Training

```bash
python3 train.py
```

Optional arguments:

- `--dataset /path/to/dataset`
- `--output /path/to/output.pkl`

The script prints progress such as:

```
[09:15:22] Training Jeffy... 10 images found, generating embeddings.
[09:15:23] Saved embeddings to /home/...
```

## Real-Time Recognition

Webcam (default camera index 0):

```bash
python3 recognize.py
```

RTSP CCTV feed:

```bash
python3 recognize.py --rtsp "rtsp://username:password@ip:port/stream"
```

Flags:

- `--embeddings /path/to/embeddings.pkl`
- `--threshold 0.50` (cosine similarity)
- `--no-display` to disable the OpenCV window (headless servers).

Terminal output examples:

```
[09:15:22] Person Detected: Jeffy | Confidence: 92.4%
[09:15:25] Unknown Person Detected
```

## Operational Guidance

- Use a 1080p camera at 25–30 FPS.
- Mount the camera at ~5–6 ft, facing the lobby entrance to minimise shadows.
- Avoid placing the camera against direct backlighting.
- The recognition loop processes every 3rd frame to balance accuracy and latency.
- The RTSP feed automatically retries on disconnections (configurable in `config.py`).

## Configuration

Adjust thresholds, paths, and retry behaviour in `config.py`. All paths resolve to absolute locations based on the project root.


