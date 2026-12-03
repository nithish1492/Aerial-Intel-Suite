
import zipfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .config import CLASSIFIER_PATH, YOLO_PATH
from .inference import classify_bytes, detect_bytes


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

app = FastAPI(
    title="Aerial Intel API",
    version="1.1.0",
    description="Bird/drone image classification and YOLO object detection API"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

ROOT = Path(__file__).resolve().parents[1]

CLASSIFICATION_ARCHIVE = (
    ROOT / "data" / "archives" / "classification_dataset.zip"
)

DETECTION_ARCHIVE = (
    ROOT / "data" / "archives" / "object_detection_dataset.zip"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_archive_files(archive_path: Path):
    """Read file names from a ZIP archive without extracting it."""

    if not archive_path.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Dataset archive not found: {archive_path.name}"
        )

    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            return [
                name
                for name in archive.namelist()
                if not name.endswith("/")
            ]

    except zipfile.BadZipFile:
        raise HTTPException(
            status_code=500,
            detail=f"Invalid ZIP archive: {archive_path.name}"
        )


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/api/health")
def health():
    return {
        "status": "operational",
        "classifier_ready": CLASSIFIER_PATH.exists(),
        "detector_ready": YOLO_PATH.exists()
    }


# --------------------------------------------------
# DATASET INTELLIGENCE
# --------------------------------------------------

@app.get("/api/dataset")
def dataset():

    classification_files = get_archive_files(
        CLASSIFICATION_ARCHIVE
    )

    detection_files = get_archive_files(
        DETECTION_ARCHIVE
    )

    result = {
        "classification": {},
        "detection": {}
    }

    # Classification dataset counts
    for split in ["train", "valid", "test"]:

        result["classification"][split] = {}

        for cls in ["bird", "drone"]:

            count = sum(
                1
                for name in classification_files
                if len(Path(name).parts) == 3
                and Path(name).parts[0] == split
                and Path(name).parts[1].lower() == cls
                and Path(name).suffix.lower() in IMAGE_EXTENSIONS
            )

            result["classification"][split][cls] = count

    # Object detection dataset counts
    for split in ["train", "valid", "test"]:

        images = sum(
            1
            for name in detection_files
            if len(Path(name).parts) == 3
            and Path(name).parts[0] == split
            and Path(name).parts[1] == "images"
            and Path(name).suffix.lower() in IMAGE_EXTENSIONS
        )

        labels = sum(
            1
            for name in detection_files
            if len(Path(name).parts) == 3
            and Path(name).parts[0] == split
            and Path(name).parts[1] == "labels"
            and Path(name).suffix.lower() == ".txt"
        )

        result["detection"][split] = {
            "images": images,
            "labels": labels
        }

    return result


# --------------------------------------------------
# IMAGE CLASSIFICATION
# --------------------------------------------------

@app.post("/api/classify")
async def classify(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Upload a valid image file."
        )

    try:
        image_bytes = await file.read()

        return classify_bytes(image_bytes)

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# --------------------------------------------------
# YOLO OBJECT DETECTION
# --------------------------------------------------

@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    confidence: float = 0.25
):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Upload a valid image file."
        )

    try:
        image_bytes = await file.read()

        confidence = max(0.01, min(0.99, confidence))

        return detect_bytes(
            image_bytes,
            confidence
        )

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
