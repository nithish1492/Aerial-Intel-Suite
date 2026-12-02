# AERIAL INTEL SUITE — Bird / Drone Vision Platform

Premium local full-stack project based on the supplied **Aerial Object Classification & Detection** project description and both supplied datasets.

## What is included

- **Backend:** FastAPI REST API for health, dataset inventory, image classification and YOLOv8 detection.
- **Frontend:** Streamlit command dashboard with premium dark visual design, responsive metric panels, tabs, hover transitions, interactive charts, image upload and prediction display.
- **Classification training:** Custom CNN, MobileNetV3-Small transfer learning and ResNet18 transfer learning.
- **Evaluation:** accuracy, weighted precision/recall/F1, confusion matrix, classification report, training history and checkpoint.
- **Detection:** YOLOv8 training, validation and inference from the supplied YOLO-format labels.
- Both source dataset ZIP archives are included under `data/archives/`.

## Dataset inspection notes

The classification archive contains:
- Train: 1,414 bird + 1,248 drone = 2,662 images
- Validation: 217 bird + 225 drone = 442 images
- Test: 121 bird + 94 drone = 215 images
- Total: 3,319 images

The detection archive contains 2,728 train, 448 validation and 224 test images (3,400 total), each split accompanied by YOLO label files. This differs from the project brief's stated 2,662 / 442 / 215 detection split; the implementation uses the actual archive contents. `data.yaml` has two classes (`Bird`, `drone`); the source labels contain class IDs 0 and 1. The provided detection archive has 81 empty annotation files, which are retained as-is.

The project brief lists detection as optional. The code supports it, but the detector is not pre-trained.

## Quick start — Windows 11

Recommended: Python 3.10 or 3.11, 8 GB RAM minimum; GPU optional. PyTorch installation can vary by CPU/CUDA configuration; if the default dependency installation fails, install the matching PyTorch build from the official PyTorch selector, then install the remaining requirements.

1. Extract this project ZIP.
2. Open the extracted `Aerial_Intel_Suite` folder in VS Code or PyCharm.
3. Open a terminal in the project root and run:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/prepare_data.py
```

Or run `setup_windows.bat` to perform the same setup.

### Train classification models

```powershell
python scripts/train_classifier.py --architecture custom_cnn --epochs 15 --batch-size 32
python scripts/train_classifier.py --architecture mobilenet_v3_small --pretrained --epochs 15 --batch-size 32
```

Architecture-specific checkpoints are saved as `models/custom_cnn.pt` and `models/mobilenet_v3_small.pt`. The MobileNetV3 deployment checkpoint is also saved as `models/best_classifier.pt`. Metrics are saved as `reports/custom_cnn_metrics.json` and `reports/mobilenet_v3_small_metrics.json`. Run the second command to use pretrained ImageNet weights (internet may be required for the initial weights download). You may also choose `--architecture resnet18`.

### Train optional YOLOv8 detector

```powershell
python scripts/train_yolo.py --epochs 40 --imgsz 640 --batch 8
```

The best weights are copied to `models/best_yolo.pt`. The script runs validation and held-out test evaluation, saving `reports/yolo_val_metrics.json` and `reports/yolo_test_metrics.json`. YOLO training is compute-intensive and may take significant time on CPU.

### Start the app

Open two terminals in the project root (activate `.venv` in both).

Terminal 1 — backend:
```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2 — frontend:
```powershell
streamlit run frontend/app.py
```

Open the Streamlit URL shown in the terminal (usually http://localhost:8501). API docs: http://127.0.0.1:8000/docs.

## Important

- The final submission package includes the trained Custom CNN, MobileNetV3 and YOLOv8 checkpoints under `models/`, together with evaluation reports under `reports/`. The dashboard loads the included MobileNetV3 and YOLOv8 checkpoints for inference.
- Classification inference uses 224×224 RGB input and ImageNet normalization. Training includes resize, horizontal flip, rotation, brightness/contrast/saturation variation and random resized crop.
- The backend returns probabilities and confidence for Bird / Drone. YOLO inference returns class, confidence and bounding-box coordinates.
- The source detection `data.yaml` uses relative paths that are not valid once extracted into this project's layout. `scripts/train_yolo.py` writes a corrected project-local YAML before training.
- For an operational safety/security deployment, collect representative field data and perform independent validation; model outputs are not authoritative threat determinations.

## Project structure

```text
Aerial_Intel_Suite/
├── backend/              # FastAPI API, models and inference
├── frontend/             # Streamlit dashboard
├── scripts/              # data preparation and training scripts
├── data/archives/        # supplied source dataset ZIPs
├── datasets/             # generated by prepare_data.py
├── models/               # trained checkpoints saved here
├── reports/              # evaluation output saved here
├── requirements.txt
├── setup_windows.bat
├── run_backend.bat
└── run_frontend.bat
```

## API endpoints

- `GET /api/health`
- `GET /api/dataset`
- `POST /api/classify` — multipart image field named `file`
- `POST /api/detect?confidence=0.25` — multipart image field named `file`

## Source dataset attribution

Detection dataset README identifies the Roboflow project `drones-and-birds-0muie` and a CC BY 4.0 license. Retain attribution when redistributing that dataset. Classification dataset archive is included as supplied; inspect its accompanying source/licensing information before external redistribution.


## Trained model bundle (included in this package)

The trained checkpoints and evaluation JSON files are included under `models/` and `reports/`. `models/best_classifier.pt` is the MobileNetV3-Small model selected for primary classification inference; `models/custom_cnn.pt` is the custom CNN comparison model; `models/best_yolo.pt` is the YOLOv8 detector.

Recorded classification test results: MobileNetV3-Small accuracy 97.21%, weighted precision 97.26%, weighted recall 97.21%, weighted F1 97.20%; Custom CNN accuracy 86.51%, weighted precision 86.50%, weighted recall 86.51%, weighted F1 86.50%. Recorded YOLOv8 held-out test results: precision 86.24%, recall 76.89%, mAP@50 79.83%, mAP@50–95 50.05%. Full metrics are in the JSON files in `reports/`.

These scores describe the supplied dataset splits and should not be interpreted as guaranteed real-world operational performance.


## Final submission notes

- Classification dataset counts match the project brief: 2,662 train, 442 validation and 215 test images.
- The supplied object-detection archive contains 2,728 train, 448 validation and 224 test images (3,400 total), rather than the 2,662 / 442 / 215 counts stated in the brief. The project uses the supplied archive as received.
- The detection archive includes 81 empty annotation text files. They are retained as supplied.
- Pixel tensors are scaled to [0, 1] by `ToTensor()` and then standardized with ImageNet channel mean and standard deviation for model input.
- The Model Operations tab reads architecture-specific evaluation reports, plots classification comparisons, confusion matrices and training curves, and displays saved YOLO metrics.
- Validate independently on new field images before any safety-critical use.
