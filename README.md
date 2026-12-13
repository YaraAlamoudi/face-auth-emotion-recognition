# Secure, Emotion-Aware Face Interface
### BSCS 4388 Computer Vision: Final Project, Biometrics and Security

**Team:** Yara Alamoudi (2310396), Haya Alsilani (2310473)  
**Instructor:** Dr. Anas Al-Tirawi | Fall 2026

This project implements two ideas from the *Biometrics and Security* category with **OpenCV**:

| # | Idea | What we built | Dataset |
|---|------|---------------|---------|
| 1 | **Face recognition for user authentication and security systems** | Enrollment + live login system: YuNet face detection, landmark alignment, SFace 128-D embeddings, cosine-similarity matching with a threshold tuned on LFW for FAR ≤ 0.1%, multi-frame confirmation, access log and intruder snapshots. Evaluated on LFW and compared against a classical LBPH baseline. | [LFW (Labeled Faces in the Wild)](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset), [official page](https://vis-www.cs.umass.edu/lfw/) |
| 5 | **Emotion recognition from facial expressions for human-computer interaction** | A CNN trained from scratch on FER-2013 (7 emotions), with augmentation and class weights. The live demo shows probabilities and an interface that adapts its message to the user's emotion. | [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) |

`app_secure_kiosk.py` combines the two: a kiosk that unlocks only for enrolled users and then responds to their emotions.

---

## Results
| Metric | Value |
|---|---|
| LFW verification accuracy (10-fold) | 99.42% ± 0.20% (6,000 pairs) |
| LFW ROC-AUC | 0.9992 |
| Security threshold (FAR ≤ 0.1%) / FRR at that threshold | 0.342 / 1.0% |
| True accept rate at FAR 0.1% | 99.0% |
| LFW identification, SFace vs LBPH (62 people) | 99.80% vs 67.50% |
| FER-2013 test accuracy (7 classes) | 61.01% |

Figures are in `results/`: ROC curve, score histogram, LBPH vs SFace bar chart, training curves, confusion matrix.  
Before/after screenshots are in `screenshots/`. 

---

## How to run

Datasets and the SFace model (too large for the repo) are attached to the [v1.0 release](https://github.com/YaraAlamoudi/face-auth-emotion-recognition/releases/tag/v1.0). 
```bash
pip install -r requirements.txt          # Python 3.10-3.12 recommended
python download_models.py                # YuNet + SFace from OpenCV Zoo
python download_datasets.py              # LFW + FER-2013 from Kaggle

# Idea 1
python idea1_evaluate_lfw.py --lfw_dir data/lfw      # metrics + tuned threshold
python idea1_enroll.py --name Sara                   # register a user (webcam)
python idea1_authenticate.py                         # live login

# Idea 2  (train on a GPU: open idea2_train_on_colab.ipynb in Google Colab)
python idea2_train_emotion_cnn.py --data_dir data/fer2013
python idea2_emotion_live.py                          # live emotion recognition

# Both together
python app_secure_kiosk.py
```
Every live script also accepts `--image photo.jpg` and saves an annotated "after" image.

## Project structure
```
common.py                    shared: YuNet detector, SFace embedder, drawing
download_models.py           gets the 2 pre-trained ONNX models
download_datasets.py         gets LFW + FER-2013 from Kaggle
idea1_evaluate_lfw.py        Idea 1: verification + identification experiments
idea1_enroll.py              Idea 1: register users
idea1_authenticate.py        Idea 1: live authentication / security system
idea2_train_emotion_cnn.py   Idea 2: train + evaluate the CNN
idea2_train_on_colab.ipynb   Idea 2: same, as a Colab notebook (free GPU)
idea2_emotion_live.py        Idea 2: live emotion recognition (HCI)
app_secure_kiosk.py          Idea 1 + Idea 2 combined
models/                      ONNX models + trained emotion_cnn.keras
results/                     metrics (.json/.txt) and plots (.png)
screenshots/                 before/after images (Unsplash test photos + LFW)
```

## Ethics and privacy
- Users' face data (`database/`) and logs are **not** published (see `.gitignore`). We store embeddings, not raw photos.
- Users enroll with their consent. Delete a user with `python idea1_enroll.py --name X --delete`.
- Known limitations: no anti-spoofing (a phone photo may fool the system), and FER-2013 has class imbalance and possible demographic bias.

## References and credits
- YuNet face detector: Wu et al., *YuNet: A Tiny Millisecond-level Face Detector*, Machine Intelligence Research, 2023. Model from [OpenCV Zoo](https://github.com/opencv/opencv_zoo).
- SFace: Zhong et al., *SFace: Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition*, IEEE TIP, 2021. Model from OpenCV Zoo.
- LBPH: Ahonen, Hadid & Pietikäinen, *Face Description with Local Binary Patterns*, IEEE TPAMI, 2006.
- LFW: Huang et al., *Labeled Faces in the Wild*, UMass Amherst Tech Report 07-49, 2007.
- FER-2013: Goodfellow et al., *Challenges in Representation Learning*, ICONIP 2013.
- Libraries: OpenCV, TensorFlow/Keras, scikit-learn, NumPy, Matplotlib.
- We used generative AI (Claude) for guidance and code scaffolding, as the course plagiarism statement permits. We ran, tested, modified and can explain all of the code.
- Test photos: free-licence images from Unsplash / Pexels (links in screenshots/photo_sources.txt); LFW sample images for Idea 1.
