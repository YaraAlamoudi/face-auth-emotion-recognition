"""
download_models.py - downloads the two pre-trained OpenCV Zoo models we use.

  * YuNet  (face detection)   ~0.2 MB
  * SFace  (face recognition) ~37 MB

Source: https://github.com/opencv/opencv_zoo  (Apache-2.0 / MIT licences)
Run once:   python download_models.py
"""
import os
import urllib.request

BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
FILES = {
    "face_detection_yunet_2023mar.onnx": BASE + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": BASE + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(out_dir, exist_ok=True)

for name, url in FILES.items():
    path = os.path.join(out_dir, name)
    if os.path.exists(path) and os.path.getsize(path) > 100_000:
        print("Already have", name)
        continue
    print("Downloading", name, "...")
    urllib.request.urlretrieve(url, path)
    print("  saved to", path, f"({os.path.getsize(path) / 1e6:.1f} MB)")
print("Done.")
