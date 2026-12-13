"""
idea1_authenticate.py - IDEA 1: live face authentication / security system.

Pipeline for every camera frame:
  camera -> YuNet detect -> align (5 landmarks) -> SFace 128-D embedding
         -> cosine similarity vs every enrolled user -> best match
         -> compare with threshold -> decision -> temporal check -> log

Security features:
  * Threshold tuned on LFW (results/threshold.json), not guessed.
  * Temporal consistency: identity must be the same on N consecutive frames
    before access is granted (one lucky frame cannot unlock it).
  * Every decision is written to logs/access_log.csv with a timestamp.
  * Unknown faces ("intruders") are saved as snapshots in logs/intruders/.
  * Only one person may stand in front of the camera during login.
  * Face must be at least 80 px wide (far/tiny faces give weak embeddings).

Live:   python idea1_authenticate.py
Image:  python idea1_authenticate.py --image test.jpg      (saves *_result.jpg)
Keys:   q = quit,  s = save screenshot,  r = reset / lock again
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np

from common import (FaceDetector, FaceEmbedder, ROOT, RESULTS_DIR,
                    SFACE_DEFAULT_THRESHOLD, GREEN, RED, YELLOW,
                    draw_banner, draw_box, draw_footer, draw_landmarks,
                    open_camera, save_screenshot)
from idea1_enroll import load_db

LOG_DIR = os.path.join(ROOT, "logs")


def load_threshold():
    p = os.path.join(RESULTS_DIR, "threshold.json")
    if os.path.exists(p):
        with open(p) as f:
            return float(json.load(f)["threshold"]), "LFW security threshold, FAR<=0.1%"
    return SFACE_DEFAULT_THRESHOLD, "OpenCV default"


class Authenticator:
    def __init__(self, threshold=None, frames_required=5, min_face=80):
        self.det, self.emb = FaceDetector(), FaceEmbedder()
        self.db = load_db()
        if not self.db:
            print("WARNING: database is empty - run idea1_enroll.py first.")
        t, src = load_threshold()
        self.threshold = threshold if threshold is not None else t
        print(f"Threshold = {self.threshold:.3f} ({'command line' if threshold else src})")
        self.frames_required = frames_required
        self.min_face = min_face            # px; tiny faces -> unreliable embeddings
        self.streak_name, self.streak = None, 0
        os.makedirs(os.path.join(LOG_DIR, "intruders"), exist_ok=True)
        self.log_path = os.path.join(LOG_DIR, "access_log.csv")
        self.last_intruder_save = 0

    # -------------------------------------------------- one face -> identity
    def identify(self, image, face):
        """Return (name or None, best_score). None means 'unknown'."""
        e = self.emb.embed(image, face)
        best_name, best = None, -1.0
        for name, rec in self.db.items():
            # compare with the user's average template AND their individual
            # samples; keep the higher -> robust to pose changes
            s = max(float(np.dot(e, rec["template"])),
                    float(np.max(rec["embeddings"] @ e)))
            if s > best:
                best_name, best = name, s
        if best >= self.threshold:
            return best_name, best
        return None, best

    # -------------------------------------------------- logging
    def log(self, decision, name, score):
        new = not os.path.exists(self.log_path)
        with open(self.log_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["timestamp", "decision", "identity", "score", "threshold"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), decision, name or "UNKNOWN",
                        f"{score:.3f}", f"{self.threshold:.3f}"])

    def save_intruder(self, frame):
        if time.time() - self.last_intruder_save > 3:     # max 1 every 3 s
            p = os.path.join(LOG_DIR, "intruders", time.strftime("intruder_%Y%m%d_%H%M%S.jpg"))
            cv2.imwrite(p, frame); self.last_intruder_save = time.time()

    # -------------------------------------------------- one frame -> decision
    def process(self, frame, draw=True):
        """Returns (status, name, view) where status is
        'NO_FACE' | 'MULTIPLE' | 'TOO_FAR' | 'CHECKING' | 'GRANTED' | 'DENIED'."""
        view = frame.copy()
        faces = self.det.detect(frame)
        if len(faces) == 0:
            self.streak_name, self.streak = None, 0
            if draw: draw_banner(view, "LOCKED - look at the camera", YELLOW)
            return "NO_FACE", None, view
        if len(faces) > 1:
            self.streak_name, self.streak = None, 0
            if draw:
                for f in faces: draw_box(view, f, YELLOW)
                draw_banner(view, "One person at a time, please", YELLOW)
            return "MULTIPLE", None, view

        face = faces[0]
        if face[2] < self.min_face:
            self.streak_name, self.streak = None, 0
            if draw:
                draw_box(view, face, YELLOW)
                draw_banner(view, "Please come closer to the camera", YELLOW)
            return "TOO_FAR", None, view
        name, score = self.identify(frame, face)
        # temporal consistency: same answer N frames in a row
        if name == self.streak_name:
            self.streak += 1
        else:
            self.streak_name, self.streak = name, 1

        if draw:
            color = GREEN if name else RED
            draw_box(view, face, color, f"{name or 'Unknown'}  {score:.2f}")
            draw_landmarks(view, face)

        if self.streak < self.frames_required:
            if draw: draw_banner(view, f"Verifying... {self.streak}/{self.frames_required}", YELLOW)
            return "CHECKING", name, view
        if name:
            if self.streak == self.frames_required: self.log("GRANTED", name, score)
            if draw: draw_banner(view, f"ACCESS GRANTED - Welcome, {name}", GREEN)
            return "GRANTED", name, view
        if self.streak == self.frames_required:
            self.log("DENIED", None, score); self.save_intruder(frame)
        if draw: draw_banner(view, "ACCESS DENIED - unknown person", RED)
        return "DENIED", None, view


def run_image(auth, path):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Cannot read {path}")
    view = img.copy()
    faces = auth.det.detect(img)
    for f in faces:
        name, score = auth.identify(img, f)
        draw_box(view, f, GREEN if name else RED, f"{name or 'Unknown'} {score:.2f}")
        draw_landmarks(view, f)
    out = os.path.splitext(path)[0] + "_result.jpg"
    cv2.imwrite(out, view)
    print(f"{len(faces)} face(s). Saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--frames", type=int, default=5, help="consecutive frames needed")
    args = ap.parse_args()

    auth = Authenticator(args.threshold, args.frames)
    if args.image:
        run_image(auth, args.image); return

    cap = open_camera(args.camera)
    fps_t, fps = time.time(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        status, name, view = auth.process(frame)
        fps = 0.9 * fps + 0.1 / max(time.time() - fps_t, 1e-6); fps_t = time.time()
        draw_footer(view, f"users: {len(auth.db)} | thr {auth.threshold:.2f} | {fps:.0f} FPS | s=screenshot r=lock q=quit")
        cv2.imshow("Face Authentication", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"): break
        if k == ord("s"): save_screenshot(view, "auth")
        if k == ord("r"): auth.streak_name, auth.streak = None, 0
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
