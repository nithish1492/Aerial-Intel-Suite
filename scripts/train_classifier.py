"""Train Custom CNN or transfer-learning classifier; writes best checkpoint and metrics."""
import argparse, json, time, copy, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from backend.model import build_model
from backend.config import CLASSIFICATION_DATA, MODEL_DIR, REPORT_DIR, IMAGE_SIZE

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--architecture",choices=["custom_cnn","mobilenet_v3_small","resnet18"],default="mobilenet_v3_small")
    ap.add_argument("--epochs",type=int,default=15); ap.add_argument("--batch-size",type=int,default=32)
    ap.add_argument("--lr",type=float,default=.0005); ap.add_argument("--pretrained",action="store_true")
    args=ap.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tf=transforms.Compose([transforms.Resize((IMAGE_SIZE,IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=.18,contrast=.18,saturation=.12),
        transforms.RandomResizedCrop(IMAGE_SIZE,scale=(.85,1.0)),
        transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    eval_tf=transforms.Compose([transforms.Resize((IMAGE_SIZE,IMAGE_SIZE)),transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    train=datasets.ImageFolder(CLASSIFICATION_DATA/"train",transform=train_tf)
    valid=datasets.ImageFolder(CLASSIFICATION_DATA/"valid",transform=eval_tf)
    test=datasets.ImageFolder(CLASSIFICATION_DATA/"test",transform=eval_tf)
    loaders={"train":DataLoader(train,args.batch_size,shuffle=True,num_workers=0),
             "valid":DataLoader(valid,args.batch_size,shuffle=False,num_workers=0),
             "test":DataLoader(test,args.batch_size,shuffle=False,num_workers=0)}
    model=build_model(args.architecture,args.pretrained).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    loss_fn=nn.CrossEntropyLoss()
    best=0.; best_state=copy.deepcopy(model.state_dict()); wait=0; history=[]; start=time.time()
    for epoch in range(args.epochs):
        row={"epoch":epoch+1}
        for phase in ["train","valid"]:
            model.train(phase=="train"); total=correct=loss_sum=0
            for x,y in loaders[phase]:
                x,y=x.to(device),y.to(device); opt.zero_grad()
                with torch.set_grad_enabled(phase=="train"):
                    out=model(x); loss=loss_fn(out,y)
                    if phase=="train": loss.backward(); opt.step()
                loss_sum+=loss.item()*y.size(0); correct+=(out.argmax(1)==y).sum().item(); total+=y.size(0)
            row[phase+"_loss"]=loss_sum/total; row[phase+"_accuracy"]=correct/total
        history.append(row); print(row)
        if row["valid_accuracy"]>best:
            best=row["valid_accuracy"]; best_state=copy.deepcopy(model.state_dict()); wait=0
            MODEL_DIR.mkdir(exist_ok=True)
            checkpoint={"state_dict":best_state,"architecture":args.architecture,
                        "class_to_idx":train.class_to_idx,"image_size":IMAGE_SIZE,
                        "validation_accuracy":best}
            arch_checkpoint = MODEL_DIR / f"{args.architecture}.pt"
            torch.save(checkpoint, arch_checkpoint)
            # The deployed classifier is MobileNetV3; keep the API's expected filename.
            if args.architecture == "mobilenet_v3_small":
                torch.save(checkpoint, MODEL_DIR / "best_classifier.pt")
        else:
            wait+=1
            if wait>=4: print("Early stopping triggered."); break
    model.load_state_dict(best_state); model.eval(); y_true=[]; y_pred=[]
    with torch.inference_mode():
        for x,y in loaders["test"]:
            pred=model(x.to(device)).argmax(1).cpu().tolist()
            y_pred.extend(pred); y_true.extend(y.tolist())
    report=classification_report(y_true,y_pred,target_names=train.classes,output_dict=True,zero_division=0)
    p,r,f,_=precision_recall_fscore_support(y_true,y_pred,average="weighted",zero_division=0)
    result={"architecture":args.architecture,"device":str(device),"training_seconds":round(time.time()-start,2),
            "best_validation_accuracy":best,"test_accuracy":accuracy_score(y_true,y_pred),
            "precision_weighted":p,"recall_weighted":r,"f1_weighted":f,
            "confusion_matrix":confusion_matrix(y_true,y_pred).tolist(),"classification_report":report,
            "history":history,"class_to_idx":train.class_to_idx}
    REPORT_DIR.mkdir(exist_ok=True)
    metrics_path = REPORT_DIR / f"{args.architecture}_metrics.json"
    metrics_path.write_text(json.dumps(result,indent=2))
    # Backward-compatible alias for MobileNetV3 deployment.
    if args.architecture == "mobilenet_v3_small":
        (REPORT_DIR/"classifier_metrics.json").write_text(json.dumps(result,indent=2))
    print(f"Saved models/{args.architecture}.pt and reports/{args.architecture}_metrics.json")
    if args.architecture == "mobilenet_v3_small":
        print("Updated deployment checkpoint: models/best_classifier.pt")
if __name__=="__main__": main()
