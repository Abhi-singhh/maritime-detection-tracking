# Maritime Object Detection & Tracking

A real-time computer vision pipeline that detects and tracks vessels, buoys, and other maritime objects in camera footage — built as groundwork for edge-deployed CV systems used in autonomous marine vehicles (USVs).

## Why this project

Object detection alone tells you *what* is in a single frame. A real USV operating at sea needs more: it needs to know that the vessel it saw two seconds ago is the *same* vessel it sees now, so it can reason about trajectories, avoid collisions, and make navigation decisions. This project builds that full pipeline — detection *and* tracking — and evaluates it with an eye toward eventual edge deployment.

## What it does

- Fine-tunes YOLOv8n on 9 maritime object classes: Boat, Buoy, Ferry, Flying bird-plane, Kayak, Other, Sail boat, Speed boat, Vessel-ship
- Adds multi-object tracking (ByteTrack, Kalman-filter based) so each detected object keeps a persistent ID across frames
- Benchmarks inference speed to evaluate real-time / edge-deployment feasibility

## Dataset

[Singapore Maritime Dataset](https://universe.roboflow.com/lyx-limyixian-gmail-com/singapore-maritime) via Roboflow Universe — 6,350 images (4,445 train / 1,270 valid / 635 test), Public Domain license. Captured from water-level maritime footage (both visible-light and NIR), which closely matches the perspective a boat-mounted camera would actually see.

## Results

**Detection (YOLOv8n, fine-tuned, 50 epochs):**

| Metric | Score |
|---|---|
| mAP50 | 0.950 |
| mAP50-95 | 0.665 |
| Precision | 0.950 |
| Recall | 0.912 |

**Per-class mAP50:**

| Class | mAP50 | mAP50-95 |
|---|---|---|
| Sail boat | 0.995 | 0.902 |
| Buoy | 0.993 | 0.686 |
| Ferry | 0.989 | 0.773 |
| Vessel-ship | 0.984 | 0.829 |
| Other | 0.961 | 0.580 |
| Boat | 0.944 | 0.698 |
| Speed boat | 0.930 | 0.648 |
| Flying bird-plane | 0.884 | 0.499 |
| Kayak | 0.869 | 0.370 |

**Inference speed comparison:**

| Runtime | Device | Avg. inference time | Approx. FPS |
|---|---|---|---|
| PyTorch | MPS (Apple M4 GPU) | 5.7ms | ~175 |
| PyTorch | CPU | 20.3ms | ~49 |
| ONNX Runtime | CPU | 25.0ms | ~40 |

GPU inference is real-time capable with strong headroom. ONNX Runtime's CPU performance was comparable to (slightly slower than) native PyTorch CPU — ONNX's practical value here is deployment **portability** rather than raw CPU speed. The real speed benefit of the ONNX export would come from pairing it with a hardware-accelerated runtime (e.g. TensorRT on NVIDIA Jetson), which wasn't tested due to lack of physical edge hardware.

**Tracking:** ByteTrack (Kalman filter + Hungarian algorithm assignment) verified to maintain stable object IDs across frame sequences, including through position changes and partial scene reentry.

## Honest limitations

- **Kayak is the weakest class** (mAP50-95 = 0.370) — likely due to small object size, low water-level profile, and visual similarity to wave/glare patterns. This is where additional data collection would help most if extending the project.
- **Dense scenes reduce label readability** — in frames with 15+ objects, bounding box labels overlap significantly. This didn't appear to affect detection accuracy, but a production system would need a decluttering strategy (e.g. label-on-hover, or distance-based grouping).
- **Tracking was validated on a short (17-frame) reconstructed clip**, not continuous raw video, since the source dataset provides individual sampled frames rather than video. Frames were stitched back together in original sequence order using OpenCV. Longer, continuous footage would give a more complete picture of tracking robustness (e.g. through occlusion or fast motion).
- **Track fragmentation was observed**: an object that is briefly occluded or drops below detection confidence can be assigned a new ID rather than recovering its original one — a known limitation of appearance-agnostic trackers like ByteTrack. This effect is likely exaggerated in the reconstructed test clip, since sampled frames are spaced further apart in time than a continuous video, producing larger inter-frame motion. A tracker with appearance/re-identification features (e.g. BoTSORT) would likely reduce this.
- **Edge deployment (Jetson, ONNX/TensorRT) was evaluated but not physically tested on embedded hardware** — see below.

## Tech stack

Python, PyTorch, Ultralytics (YOLOv8), OpenCV, ByteTrack, Streamlit, Roboflow (dataset), Jupyter Notebook

## Notes from building this

- **Streamlit model caching and tracker state**: caching the loaded model with `@st.cache_resource` (necessary to avoid reloading weights on every interaction) also persists the tracker's internal ID counter across separate runs in the same session. Fixed by explicitly resetting `model.predictor = None` at the start of each new tracking run, so ID numbering restarts cleanly per video while still avoiding the cost of reloading the model itself.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Train
python scripts/train.py

# Run detection on an image or folder
python scripts/predict.py --source path/to/images

# Run detection + tracking on a video
python scripts/track.py --source path/to/video.mp4
```

## Roadmap

- [x] ONNX export + CPU/GPU latency benchmarking
- [x] Streamlit demo app (upload video → live detection + tracking overlay)
- [ ] GitHub Actions CI smoke test
