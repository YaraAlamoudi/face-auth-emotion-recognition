"""
download_datasets.py - downloads the two public datasets from Kaggle.

  * LFW  (Labeled Faces in the Wild)  -> Idea 1 evaluation
        https://www.kaggle.com/datasets/jessicali9530/lfw-dataset
  * FER-2013                           -> Idea 2 training/testing
        https://www.kaggle.com/datasets/msambare/fer2013

Uses the official `kagglehub` package (pip install kagglehub).
If it asks for credentials: kaggle.com -> Settings -> API -> Create New Token,
or simply download the two zips manually from the links above and unzip them
into the data/ folder.
"""
import os
import shutil
import kagglehub

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)

for slug, target in [("jessicali9530/lfw-dataset", "lfw"),
                     ("msambare/fer2013", "fer2013")]:
    dst = os.path.join(DATA, target)
    if os.path.exists(dst):
        print("Already have", dst)
        continue
    print("Downloading", slug, "...")
    src = kagglehub.dataset_download(slug)       # cached download folder
    shutil.copytree(src, dst)
    print("  ->", dst)

print("\nDone. Folder layout:")
print("  data/lfw/...      (person-name folders of .jpg images)")
print("  data/fer2013/train/<emotion>/*.jpg  and  data/fer2013/test/<emotion>/*.jpg")
