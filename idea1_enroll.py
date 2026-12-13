"""
idea1_enroll.py - IDEA 1: register (enroll) a user into the face database.

Enrollment = "sign-up". We store several embeddings of the user's face,
NOT the photos themselves (plus one small thumbnail for the GUI).

From the webcam (recommended for the live demo):
    python idea1_enroll.py --name Sara
      -> look at the camera, slowly turn your head a little left/right/up/down.
         It auto-captures 15 good samples. Press q to cancel.

From a folder of photos:
    python idea1_enroll.py --name Sara --images path/to/sara_photos

Quality checks before a sample is accepted:
  * exactly ONE face in the frame (avoids enrolling the wrong person)
  * detector confidence >= 0.9
  * face at least 100 px wide (small faces = blurry embeddings)
  * at least 0.3 s between samples (so we get different poses)
"""
import argparse
import glob
import os
import pickle
import time

import cv2
import numpy as np

from common import (FaceDetector, FaceEmbedder, ROOT, GREEN, RED, YELLOW,
                    draw_box, draw_banner, draw_footer, draw_landmarks, open_camera)

DB_PATH = os.path.join(ROOT, "database", "face_db.pkl")


def load_db():
    if os.path.exists(DB_PATH):
        with open(DB_PATH, "rb") as f:
            return pickle.load(f)
    return {}


def save_db(db):
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with open(DB_PATH, "wb") as f:
        pickle.dump(db, f)


def add_user(db, name, embeddings, thumbnail):
    emb = np.array(embeddings, dtype=np.float32)
    mean = emb.mean(axis=0)
    mean /= np.linalg.norm(mean)            # re-normalise the averaged vector
    db[name] = {"embeddings": emb, "template": mean, "thumbnail": thumbnail,
                "enrolled_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_db(db)
    print(f"Enrolled '{name}' with {len(emb)} samples. Users in DB: {list(db)}")


def good_face(faces, min_size=100, min_score=0.9):
    if len(faces) != 1:
        return None, "Need exactly ONE face" if len(faces) else "No face"
    f = faces[0]
    if f[14] < min_score:
        return None, "Low confidence - face the camera"
    if f[2] < min_size:
        return None, "Come closer"
    return f, "OK"


def enroll_from_camera(name, n_samples, camera):
    det, emb = FaceDetector(), FaceEmbedder()
    cap = open_camera(camera)
    samples, thumb, last = [], None, 0.0
    while len(samples) < n_samples:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)          # mirror view feels natural
        view = frame.copy()
        face, msg = good_face(det.detect(frame))
        if face is not None:
            draw_box(view, face, GREEN, f"{len(samples)}/{n_samples}")
            draw_landmarks(view, face)
            if time.time() - last > 0.3:
                aligned = emb.align(frame, face)
                samples.append(emb.embed_aligned(aligned))
                thumb = aligned
                last = time.time()
        draw_banner(view, f"ENROLLING {name}: {msg}", GREEN if face is not None else RED)
        draw_footer(view, "Turn your head slightly in different directions | q = cancel")
        cv2.imshow("Enrollment", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Cancelled."); samples = []
            break
    cap.release(); cv2.destroyAllWindows()
    return samples, thumb


def enroll_from_folder(name, folder):
    det, emb = FaceDetector(score_threshold=0.7), FaceEmbedder()
    samples, thumb = [], None
    paths = sorted(glob.glob(os.path.join(folder, "*")))
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        face = FaceDetector.largest(det.detect(img))
        if face is None:
            print("  no face in", p); continue
        aligned = emb.align(img, face)
        samples.append(emb.embed_aligned(aligned)); thumb = aligned
    return samples, thumb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--images", help="folder of photos instead of webcam")
    ap.add_argument("--samples", type=int, default=15)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--delete", action="store_true", help="remove this user")
    args = ap.parse_args()

    db = load_db()
    if args.delete:
        db.pop(args.name, None); save_db(db); print("Deleted", args.name); return

    if args.images:
        samples, thumb = enroll_from_folder(args.name, args.images)
    else:
        samples, thumb = enroll_from_camera(args.name, args.samples, args.camera)
    if len(samples) < 3:
        print("Not enough good samples - nothing saved."); return
    add_user(db, args.name, samples, thumb)


if __name__ == "__main__":
    main()
