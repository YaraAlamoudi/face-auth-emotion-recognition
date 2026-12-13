"""
idea2_emotion_live.py - IDEA 2: real-time emotion recognition for
Human-Computer Interaction (HCI).

Pipeline per frame:
  camera -> YuNet face detection -> crop face (+margin) -> grayscale
         -> resize 48x48 (same as FER-2013) -> CNN -> 7 probabilities
         -> smooth over last frames -> label + probability bars
         -> HCI response: the interface reacts to the user's emotion

Live:   python idea2_emotion_live.py
Image:  python idea2_emotion_live.py --image test.jpg   (saves *_emotion.jpg)
Keys:   q = quit,  s = screenshot
"""
import argparse
import json
import os
import time
from collections import deque

import cv2
import numpy as np

from common import (FaceDetector, MODELS_DIR, WHITE, BLACK, crop_face,
                    draw_box, draw_banner, draw_footer, open_camera, save_screenshot)

DEFAULT_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# BGR colours per emotion
COLORS = {"angry": (0, 0, 220), "disgust": (0, 140, 0), "fear": (160, 0, 160),
          "happy": (0, 200, 255), "neutral": (160, 160, 160), "sad": (200, 100, 0),
          "surprise": (255, 200, 0)}

# The "HCI" part: how the interface adapts to the user's emotional state.
HCI_RESPONSES = {
    "happy": "Great mood! Keep going :)",
    "neutral": "All good - focused mode.",
    "sad": "Feeling down? Maybe take a short break.",
    "angry": "Frustrated? Want simpler instructions?",
    "fear": "Something worrying? Help is one click away.",
    "surprise": "Surprised? Here's what just changed...",
    "disgust": "Not liking this? Tell us what to improve.",
}


class EmotionRecognizer:
    def __init__(self, model_path=None, smooth=6):
        import tensorflow as tf                       # imported here: slow import
        model_path = model_path or os.path.join(MODELS_DIR, "emotion_cnn.keras")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"{model_path} not found - train with idea2_train_emotion_cnn.py")
        self.model = tf.keras.models.load_model(model_path)
        lp = os.path.join(MODELS_DIR, "emotion_labels.json")
        self.labels = json.load(open(lp)) if os.path.exists(lp) else DEFAULT_LABELS
        self.history = deque(maxlen=smooth)   # last N probability vectors

    @staticmethod
    def preprocess(image_bgr, face_row):
        """Make the live face look like a FER-2013 training image."""
        crop = crop_face(image_bgr, face_row, margin=0.1)
        if crop is None:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
        # NOTE: no /255 here - the model has its own Rescaling layer
        return gray.reshape(1, 48, 48, 1).astype("float32")

    def predict(self, image_bgr, face_row, smooth=True):
        x = self.preprocess(image_bgr, face_row)
        if x is None:
            return None
        p = self.model(x, training=False).numpy()[0]   # faster than .predict for 1 image
        if smooth:
            self.history.append(p)
            p = np.mean(self.history, axis=0)           # moving average -> no flicker
        return p


def draw_prob_bars(img, labels, probs, x0=10, y0=55):
    # semi-transparent dark panel so the text is readable on any background
    x2, y2 = min(img.shape[1], x0 + 285), min(img.shape[0], y0 + 22 * len(labels) + 6)
    roi = img[y0 - 4:y2, x0 - 6:x2]
    img[y0 - 4:y2, x0 - 6:x2] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)
    for i, (lab, p) in enumerate(zip(labels, probs)):
        y = y0 + i * 22
        cv2.putText(img, f"{lab:>8}", (x0, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        cv2.rectangle(img, (x0 + 80, y + 2), (x0 + 80 + 150, y + 16), BLACK, -1)
        cv2.rectangle(img, (x0 + 80, y + 2), (x0 + 80 + int(150 * p), y + 16), COLORS.get(lab, WHITE), -1)
        cv2.putText(img, f"{p * 100:4.0f}%", (x0 + 236, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)


def annotate(view, frame, det, rec, smooth=True, greeting=None):
    faces = det.detect(frame)
    main = FaceDetector.largest(faces)
    top = None
    for f in faces:
        is_main = main is not None and np.array_equal(f, main)
        # smoothing only for the main (largest) face; we don't track others
        p = rec.predict(frame, f, smooth=smooth and is_main)
        if p is None:
            continue
        lab = rec.labels[int(np.argmax(p))]
        draw_box(view, f, COLORS.get(lab, WHITE), f"{lab} {p.max() * 100:.0f}%")
        if is_main:
            top = (lab, p)
    if top:
        lab, p = top
        draw_prob_bars(view, rec.labels, p)
        msg = HCI_RESPONSES.get(lab, "")
        draw_banner(view, (f"{greeting}: " if greeting else "") + msg, COLORS.get(lab, BLACK))
    else:
        rec.history.clear()
        draw_banner(view, "No face detected", (80, 80, 80))
    return top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model")
    args = ap.parse_args()

    det, rec = FaceDetector(), EmotionRecognizer(args.model)

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"Cannot read {args.image}")
        view = img.copy()
        annotate(view, img, det, rec, smooth=False)
        out = os.path.splitext(args.image)[0] + "_emotion.jpg"
        cv2.imwrite(out, view); print("Saved", out); return

    cap = open_camera(args.camera)
    t, fps = time.time(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        view = frame.copy()
        annotate(view, frame, det, rec)
        fps = 0.9 * fps + 0.1 / max(time.time() - t, 1e-6); t = time.time()
        draw_footer(view, f"{fps:.0f} FPS | s = screenshot | q = quit")
        cv2.imshow("Emotion Recognition (HCI)", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"): break
        if k == ord("s"): save_screenshot(view, "emotion")
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
