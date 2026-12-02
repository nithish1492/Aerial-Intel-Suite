import io, torch
from PIL import Image
from torchvision import transforms
from .config import CLASSIFIER_PATH, IMAGE_SIZE, CLASSES, YOLO_PATH
from .model import build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PREPROCESS = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([.485,.456,.406],[.229,.224,.225])
])

def load_classifier():
    if not CLASSIFIER_PATH.exists(): return None, None
    try:
        ckpt=torch.load(CLASSIFIER_PATH,map_location=DEVICE,weights_only=False)
        arch=ckpt.get("architecture","mobilenet_v3_small")
        model=build_model(arch,pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.to(DEVICE).eval()
        return model, ckpt
    except Exception as exc:
        raise RuntimeError(f"Could not load classifier checkpoint: {exc}")

def classify_bytes(raw):
    model, meta=load_classifier()
    if model is None:
        return {"available":False,"message":"No trained classifier checkpoint found. Run scripts/train_classifier.py first."}
    image=Image.open(io.BytesIO(raw)).convert("RGB")
    x=PREPROCESS(image).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        probs=torch.softmax(model(x),dim=1)[0].cpu().tolist()
    idx=int(max(range(len(probs)),key=lambda i:probs[i]))
    return {"available":True,"prediction":CLASSES[idx],"confidence":round(probs[idx]*100,2),
            "probabilities":{CLASSES[i]:round(probs[i]*100,2) for i in range(2)},
            "architecture":meta.get("architecture","unknown"),"device":str(DEVICE)}

def detect_bytes(raw, conf=.25):
    if not YOLO_PATH.exists():
        return {"available":False,"message":"No trained YOLO checkpoint found. Run scripts/train_yolo.py first."}
    from ultralytics import YOLO
    import numpy as np
    image=Image.open(io.BytesIO(raw)).convert("RGB")
    model=YOLO(str(YOLO_PATH))
    result=model.predict(np.array(image),conf=conf,verbose=False)[0]
    detections=[]
    for b in result.boxes:
        cls=int(b.cls.item())
        detections.append({"class":str(result.names.get(cls,cls)),
            "confidence":round(float(b.conf.item())*100,2),
            "box_xyxy":[round(float(v),1) for v in b.xyxy[0].tolist()]})
    return {"available":True,"detections":detections,"count":len(detections)}
