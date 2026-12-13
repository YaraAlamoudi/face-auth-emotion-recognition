"""
app_secure_kiosk.py - BOTH IDEAS TOGETHER (best for the live demo).

A "smart secure kiosk":
  1. LOCKED   -> Idea 1 face authentication. Unknown person = ACCESS DENIED
                 (logged + snapshot). Enrolled user = ACCESS GRANTED.
  2. UNLOCKED -> Idea 2 emotion recognition personalises the interface for the
                 logged-in user ("Sara: Feeling down? Maybe take a short break.")
                 and records a mood timeline for the session.
  3. Auto-lock if the user's face is missing for 5 seconds, or press l.

Run:   python app_secure_kiosk.py
Keys:  l = lock, s = screenshot, q = quit
"""
import argparse
import csv
import os
import time

import cv2

from common import ROOT, draw_footer, open_camera, save_screenshot
from idea1_authenticate import Authenticator
from idea2_emotion_live import EmotionRecognizer, annotate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--lock_after", type=float, default=5.0)
    args = ap.parse_args()

    auth = Authenticator()
    emo = EmotionRecognizer()
    cap = open_camera(args.camera)

    state, user, last_seen = "LOCKED", None, 0.0
    mood_log = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        if state == "LOCKED":
            status, name, view = auth.process(frame)
            if status == "GRANTED":
                state, user, last_seen = "UNLOCKED", name, time.time()
                emo.history.clear()
        else:
            view = frame.copy()
            top = annotate(view, frame, auth.det, emo, greeting=user)
            if top:
                last_seen = time.time()
                mood_log.append((time.strftime("%H:%M:%S"), user, top[0], float(top[1].max())))
            if time.time() - last_seen > args.lock_after:
                state, user = "LOCKED", None
                auth.streak_name, auth.streak = None, 0

        draw_footer(view, f"state: {state}{' (' + user + ')' if user else ''} | l=lock s=screenshot q=quit")
        cv2.imshow("Secure Emotion-Aware Kiosk", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"): break
        if k == ord("s"): save_screenshot(view, "kiosk")
        if k == ord("l"):
            state, user = "LOCKED", None
            auth.streak_name, auth.streak = None, 0

    cap.release(); cv2.destroyAllWindows()
    if mood_log:
        os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
        p = os.path.join(ROOT, "logs", time.strftime("mood_log_%Y%m%d_%H%M%S.csv"))
        with open(p, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["time", "user", "emotion", "confidence"]); w.writerows(mood_log)
        print("Mood timeline saved to", p)


if __name__ == "__main__":
    main()
