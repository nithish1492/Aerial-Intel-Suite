"""Optional YOLOv8 training on the supplied detection dataset."""
from pathlib import Path
import sys, yaml, argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.config import DETECTION_DATA, MODEL_DIR
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="yolov8n.pt"); p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--imgsz",type=int,default=640); p.add_argument("--batch",type=int,default=8)
    a=p.parse_args()
    data={"path":str(DETECTION_DATA.resolve()),"train":"train/images","val":"valid/images",
          "test":"test/images","nc":2,"names":["Bird","Drone"]}
    yml=DETECTION_DATA/"data.yaml"; yml.write_text(yaml.safe_dump(data,sort_keys=False))
    from ultralytics import YOLO
    model=YOLO(a.model)
    result=model.train(data=str(yml),epochs=a.epochs,imgsz=a.imgsz,batch=a.batch,
                       project=str(ROOT/"runs"/"detect"),name="aerial_intel",patience=8)
    best=Path(result.save_dir)/"weights"/"best.pt"
    MODEL_DIR.mkdir(exist_ok=True)
    import shutil; shutil.copy2(best,MODEL_DIR/"best_yolo.pt")
    model=YOLO(str(best))
    val_metrics=model.val(data=str(yml),split="val",imgsz=a.imgsz,batch=a.batch)
    test_metrics=model.val(data=str(yml),split="test",imgsz=a.imgsz,batch=a.batch,
                           project=str(ROOT/"runs"/"detect"),name="aerial_intel_test",plots=True)
    MODEL_DIR.mkdir(exist_ok=True)
    from backend.config import REPORT_DIR
    REPORT_DIR.mkdir(exist_ok=True)
    def serialise(metrics):
        return {k: float(v) for k,v in metrics.results_dict.items()
                if isinstance(v,(int,float))}
    (REPORT_DIR/"yolo_val_metrics.json").write_text(
        __import__("json").dumps(serialise(val_metrics),indent=2))
    (REPORT_DIR/"yolo_test_metrics.json").write_text(
        __import__("json").dumps(serialise(test_metrics),indent=2))
    print("Best detector copied to models/best_yolo.pt")
    print("Validation metrics:", val_metrics.results_dict)
    print("Test metrics:", test_metrics.results_dict)
    print("Saved reports/yolo_val_metrics.json and reports/yolo_test_metrics.json")
if __name__=="__main__": main()
