# Self-Supervised Fixed-Scene Adaptation for Object Detection in Surveillance

> **Thesis**: [Self-Supervised Fixed-Scene Adaptation for Object-Detection in Real-Time Surveillance: A Comparative Study of YOLO11 and RF-DETR](https://odr.chalmers.se/items/532c5df2-fa51-4a82-ad39-d409bada9d90)
> Master's Thesis · Data Science and AI (MPDSC) · Chalmers University of Technology · 2026

## Resources
- **Thesis paper**: [Chalmers ODR](https://odr.chalmers.se/items/532c5df2-fa51-4a82-ad39-d409bada9d90)
- **Results from paper**: [Google Drive](https://drive.google.com/file/d/1MGh39D60ABJqpV5julFMra5O2DJtdge5/view?usp=drive_link)
- **RF-DETR (base repo with models)**: [roboflow/rf-detr](https://github.com/roboflow/rf-detr)
- **Ultralytics/YOLO11 implementation**: [JJjulle/ultralytics-100scenes-background](https://github.com/JJjulle/ultralytics-100scenes-background)
- **Scenes100 label creation**: [JJjulle/Scenes100_labeling](https://github.com/JJjulle/Scenes100_labeling)
- **Raw data frames (last 9000 frames of all Scenes100 videos)**: [Google Drive](https://drive.google.com/file/d/1EFEWIYSEXSE3RR2GWI5WgOkmDD7RQ430/view?usp=drive_link)

---

## Abstract
This thesis investigates self-supervised fixed-scene adaptation for real-time object detectors in an edge-computing surveillance context. While modern object detectors achieve strong results on general-purpose benchmarks, deployment in static camera scenes introduces distinct challenges: domain shift to a specific viewpoint, limited availability of scene-specific labels, and stringent compute and memory budgets on-device. At the same time, the stationary background of surveillance footage provides exploitable structure, as do the temporal dependencies of video frames.

This study conducts a comparative analysis of two state-of-the-art object detection architectures: the Transformer-based RF-DETR and the CNN-based YOLO11, evaluated on the 100Scenes dataset across a broad range of surveillance environments. Experimental results demonstrate that RF-DETR consistently achieves higher accuracy, smoother convergence, and greater robustness than YOLO11, albeit with higher hardware demands. YOLO11 variants (with a frozen backbone) leverage the larger trainable capacity of the neck and head to enable high scene-specific adaptability — yielding significant gains under quality labelling but showing greater sensitivity to imperfect pseudo-labels and a higher risk of overfitting.

The experimental design spans more than 3 400 distinct runs, systematically varying model scale, adaptation strategy, and environmental conditions. Key findings:

1. **Model scale**: A small specialised model can compete with substantially larger general models.
2. **Self-supervised labelling**: A proposed on-device strategy integrating SAHI with a bidirectional ByteTrack implementation provided reliable performance gains across all architectures by recovering hard negatives — specifically small, occluded, and low-confidence instances.
3. **Background-context fusion (BF)**: Consistently improved RF-DETR performance in general, but proved inconsistent for YOLO11 and failed to increase robustness against seasonality, suggesting it induced background-dependent overfitting.
4. **Seasonal domain shift**: All models trained on summer scenes exhibit a relative performance decrease compared with non-adapted models when evaluated on winter scenes.

## Installation

```bash
pip install rfdetr
pip install -e .
```

---

## Training

The training entrypoint is [train.py](train.py). Run it to train on Scenes100.

### What train.py does
- Imports RF-DETR trainers (`RFDETRMedium`, `RFDETRNano`).
- Iterates over a list of Scenes100 video IDs (`videos`).
- Sweeps training settings via `resolutions` and `freeze_options`, building a `run_suffix` like `_res640_frzTrue` to keep outputs separate.
- Runs fusion and/or non-fusion flows depending on the `fusion_run` / `normal_run` flags.

### Running training
From the repo root:

```
python train.py
```

Training outputs are written to `OUTPUT_ROOT` defined inside the script, namespaced by video ID and `run_suffix` so runs never overwrite each other.

### Key configuration knobs
| Variable | Description |
|---|---|
| `videos` | Scenes100 video IDs to train on |
| `train_config` | Base training parameters (epochs, batch size, resolution, etc.) |
| `resolutions` / `freeze_options` | Sweep over input size and backbone-freezing choices |
| `fusion_run` / `normal_run` | Toggle fusion and/or standard training |
| `box_loss_type` | Set to `"siou"` — uses **SIoU loss** instead of the default GIoU |

### How Scenes100 is wired in
Dataset-specific arguments are passed directly into each trainer call:
- `dataset_file="scenes100"`
- `scenes100_path=<your_scenes100_root>`
- `ann_file=<train_annotations_for_video>`
- `ann_file_valid=<validation_annotations_for_video>`
- `video_id=<video>`

### Fusion
When `fusion_run = True`, trainers are constructed with `fusion=True` (e.g. `RFDETRNano(fusion=True)`), enabling background-context fusion. Set to `False` to run standard training only.

---

## Scripts

Beyond [train.py](train.py), the repo includes several utility scripts:

| Script | Purpose |
|---|---|
| [eval_100scenes_masked.py](eval_100scenes_masked.py) | Runs COCO evaluation over all 100 Scenes100 videos for a given checkpoint. Called by `eval_experiments.sh`. |
| [eval_experiments.sh](eval_experiments.sh) | Batch-evaluates multiple checkpoints across all video IDs. Configure `SCENES100_PATH`, `CHECKPOINT_BASE_DIR`, and `OUTPUT_BASE_DIR` at the top. |
| [check_eval.sh](check_eval.sh) | Checks which of the 100 per-video evaluation folders are present/missing in a given output directory. Useful for spotting incomplete runs. |
| [benchmark.py](benchmark.py) | Measures inference latency of a checkpoint. Usage: `python benchmark.py --checkpoint <path> --scale nano\|medium [--fusion]` |
| [predict_test.py](predict_test.py) | Runs inference on a single image and visualises detections. Useful for quick sanity-checking a trained checkpoint. |
| [expot_model_onnx.py](expot_model_onnx.py) | Exports a trained RF-DETR checkpoint to ONNX format. |
| [conoslidate_tensorboard.py](conoslidate_tensorboard.py) | Scrapes TensorBoard event files across all run folders and consolidates metrics into a single CSV for analysis. |
| [sample_files_from_folder.py](sample_files_from_folder.py) | Samples N frames evenly from a Scenes100 video folder and copies them to a destination — useful for quickly inspecting a scene. |

---

## Data setup
The Scenes100 dataset is required to run training. Obtain it from either source:

1. **Official Scenes100 repo** (cvlab-stonybrook): [github.com/cvlab-stonybrook/scenes100](https://github.com/cvlab-stonybrook/scenes100) — follow their download instructions to get the raw frames and annotations.
2. **Pre-extracted last 9000 frames** (used in this thesis): [Google Drive](https://drive.google.com/file/d/1EFEWIYSEXSE3RR2GWI5WgOkmDD7RQ430/view?usp=drive_link)

Once downloaded, update the three path constants in [train.py](train.py):

```python
SCENES100_PATH = "/path/to/scenes100"   # root of scenes100 dataset
LABELS_PATH    = "/path/to/labels"       # COCO-format .json.gz annotation files
OUTPUT_ROOT    = "/path/to/output"       # where training runs are written
```

---

## Acknowledgements
- **[cvlab-stonybrook/scenes100](https://github.com/cvlab-stonybrook/scenes100)** — for the Scenes100 benchmark dataset and associated code that this work builds on.
- **[roboflow/rf-detr](https://github.com/roboflow/rf-detr)** — for the RF-DETR model architecture and training framework used as the base.

