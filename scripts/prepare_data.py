"""Extract the two supplied source archives into the project datasets/ folder."""
from pathlib import Path
import zipfile, shutil
ROOT=Path(__file__).resolve().parents[1]
ARCH=ROOT/"data"/"archives"
DEST=ROOT/"datasets"
def extract(name, target):
    archive=ARCH/name
    if not archive.exists(): raise FileNotFoundError(archive)
    out=DEST/target
    if out.exists(): shutil.rmtree(out)
    out.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z: z.extractall(out)
    print(f"Extracted {name} -> {out}")
if __name__=="__main__":
    extract("classification_dataset.zip","classification")
    extract("object_detection_dataset.zip","detection")
    print("Dataset preparation complete.")
