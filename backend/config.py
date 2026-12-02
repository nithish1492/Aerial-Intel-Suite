from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
CLASSIFICATION_DATA = DATA / "classification"
DETECTION_DATA = DATA / "detection"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
CLASSIFIER_PATH = MODEL_DIR / "best_classifier.pt"
YOLO_PATH = MODEL_DIR / "best_yolo.pt"
IMAGE_SIZE = 224
CLASSES = ["Bird", "Drone"]
