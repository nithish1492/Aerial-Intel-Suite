from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from collections import Counter
from .config import CLASSIFICATION_DATA, DETECTION_DATA, CLASSIFIER_PATH, YOLO_PATH
from .inference import classify_bytes, detect_bytes
app=FastAPI(title="Aerial Intel API",version="1.0.0",
    description="Bird/drone image classification and YOLO object detection API")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])

@app.get("/api/health")
def health():
    return {"status":"operational","classifier_ready":CLASSIFIER_PATH.exists(),
            "detector_ready":YOLO_PATH.exists()}

@app.get("/api/dataset")
def dataset():
    result={"classification":{},"detection":{}}
    for split in ["train","valid","test"]:
        result["classification"][split]={}
        for cls in ["bird","drone"]:
            p=CLASSIFICATION_DATA/split/cls
            result["classification"][split][cls]=len(list(p.glob("*"))) if p.exists() else 0
        img=DETECTION_DATA/split/"images"
        lab=DETECTION_DATA/split/"labels"
        result["detection"][split]={"images":len(list(img.glob("*"))) if img.exists() else 0,
                                    "labels":len(list(lab.glob("*.txt"))) if lab.exists() else 0}
    return result

@app.post("/api/classify")
async def classify(file:UploadFile=File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400,"Upload a valid image file.")
    try: return classify_bytes(await file.read())
    except Exception as e: raise HTTPException(500,str(e))

@app.post("/api/detect")
async def detect(file:UploadFile=File(...),confidence:float=.25):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400,"Upload a valid image file.")
    try: return detect_bytes(await file.read(),max(.01,min(.99,confidence)))
    except Exception as e: raise HTTPException(500,str(e))
