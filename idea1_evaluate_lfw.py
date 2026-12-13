"""
idea1_evaluate_lfw.py - IDEA 1 (Face recognition for authentication): EVALUATION

What this script proves, with numbers:
  Experiment A - VERIFICATION ("is this the same person?")  <- what a login does
      * builds 3000 genuine pairs + 3000 impostor pairs from LFW (fixed seed)
      * scores each pair with SFace cosine similarity
      * 10-fold cross-validation: pick the threshold on 9 folds, test on the
        10th (so the threshold is never tuned on the data it is tested on)
      * reports accuracy, ROC-AUC, FAR, FRR, TAR@FAR, and saves the tuned
        threshold to results/threshold.json for the live system
  Experiment B - IDENTIFICATION ("who is this?") and a classical baseline
      * people with >= 20 images, 50/50 split per person
      * deep model: SFace embeddings + nearest class-centroid
      * classical baseline: OpenCV LBPH (Local Binary Pattern Histograms)

Usage:
  python idea1_evaluate_lfw.py --lfw_dir data/lfw
  python idea1_evaluate_lfw.py --lfw_dir data/lfw --pairs 1000   (faster)
"""
import argparse
import json
import os
import random
import time
from collections import defaultdict

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # save plots to files, no window
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

from common import FaceDetector, FaceEmbedder, RESULTS_DIR, SFACE_DEFAULT_THRESHOLD


# ---------------------------------------------------------------- dataset
def index_lfw(lfw_dir):
    """Group every .jpg by its parent folder (LFW = one folder per person).
    Works no matter how deeply the Kaggle zip nests the folders."""
    people = defaultdict(list)
    for root, _, files in os.walk(lfw_dir):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                people[root].append(os.path.join(root, f))
    people = {os.path.basename(k): sorted(v) for k, v in people.items()}
    if not people:
        raise SystemExit(f"No images found under {lfw_dir}")
    return people


def make_pairs(people, n_pairs, seed):
    """n_pairs genuine (same person) + n_pairs impostor (different people)."""
    rng = random.Random(seed)              # fixed seed -> reproducible results
    multi = [p for p, imgs in people.items() if len(imgs) >= 2]
    names = list(people)
    genuine, impostor = set(), set()
    while len(genuine) < n_pairs:
        p = rng.choice(multi)
        a, b = rng.sample(people[p], 2)
        genuine.add(tuple(sorted((a, b))))
    while len(impostor) < n_pairs:
        p1, p2 = rng.sample(names, 2)
        a, b = rng.choice(people[p1]), rng.choice(people[p2])
        impostor.add(tuple(sorted((a, b))))
    pairs = [(a, b, 1) for a, b in genuine] + [(a, b, 0) for a, b in impostor]
    rng.shuffle(pairs)
    return pairs


# ---------------------------------------------------------------- embeddings
class EmbeddingCache:
    """Each image is detected + embedded only once, even if used in many pairs."""

    def __init__(self):
        self.det = FaceDetector(score_threshold=0.6)   # a bit lower: LFW is hard
        self.emb = FaceEmbedder()
        self.cache, self.aligned, self.failed = {}, {}, set()

    def get(self, path):
        if path in self.cache:
            return self.cache[path]
        img = cv2.imread(path)
        face = None
        if img is not None:
            face = FaceDetector.most_central(self.det.detect(img), img.shape)
        if face is None:
            self.failed.add(path)
            self.cache[path] = None
            return None
        aligned = self.emb.align(img, face)
        self.aligned[path] = aligned
        self.cache[path] = self.emb.embed_aligned(aligned)
        return self.cache[path]


# ---------------------------------------------------------------- metrics
def accuracy_at(scores, labels, thr):
    pred = scores >= thr
    return float(np.mean(pred == labels.astype(bool)))


def best_threshold(scores, labels):
    """Try every candidate threshold, keep the one with the best accuracy."""
    cands = np.linspace(-0.2, 1.0, 1201)
    accs = [accuracy_at(scores, labels, t) for t in cands]
    return float(cands[int(np.argmax(accs))])


def far_frr(scores, labels, thr):
    g, i = scores[labels == 1], scores[labels == 0]
    far = float(np.mean(i >= thr))         # impostors wrongly ACCEPTED
    frr = float(np.mean(g < thr))          # genuine users wrongly REJECTED
    return far, frr


def tar_at_far(scores, labels, target_far):
    fpr, tpr, _ = roc_curve(labels, scores)
    ok = fpr <= target_far
    return float(tpr[ok].max()) if ok.any() else 0.0


# ---------------------------------------------------------------- experiment A
def run_verification(people, cache, n_pairs, seed, out):
    pairs = make_pairs(people, n_pairs, seed)
    print(f"[A] Verification on {len(pairs)} pairs ({n_pairs} genuine + {n_pairs} impostor)")
    scores, labels = [], []
    t0 = time.time()
    for k, (a, b, y) in enumerate(pairs):
        ea, eb = cache.get(a), cache.get(b)
        # If a face is not detected we cannot verify -> count as score -1
        # (i.e. "reject"). We keep these pairs so the result stays honest.
        s = float(np.dot(ea, eb)) if ea is not None and eb is not None else -1.0
        scores.append(s); labels.append(y)
        if (k + 1) % 500 == 0:
            print(f"    {k + 1}/{len(pairs)} pairs  ({time.time() - t0:.0f}s)")
    scores, labels = np.array(scores), np.array(labels)

    # ---- 10-fold cross-validation for the threshold
    folds = np.array_split(np.arange(len(scores)), 10)
    fold_acc, fold_thr = [], []
    for f in range(10):
        test = folds[f]
        train = np.concatenate([folds[j] for j in range(10) if j != f])
        thr = best_threshold(scores[train], labels[train])
        fold_thr.append(thr)
        fold_acc.append(accuracy_at(scores[test], labels[test], thr))
    final_thr = float(np.mean(fold_thr))

    # ---- SECURITY operating point: the lowest threshold that lets through
    # at most 0.1% of impostors (FAR <= 0.1%). For a login system a false
    # ACCEPT (stranger gets in) is much worse than a false REJECT (user tries
    # again), so the live system uses this stricter threshold.
    imp = np.sort(scores[labels == 0])
    k = int(np.floor(0.001 * len(imp)))          # impostors we may let through
    secure_thr = float(imp[len(imp) - 1 - k] + 1e-6) if len(imp) else final_thr
    secure_thr = max(secure_thr, final_thr)

    auc = roc_auc_score(labels, scores)
    far, frr = far_frr(scores, labels, final_thr)
    far_d, frr_d = far_frr(scores, labels, SFACE_DEFAULT_THRESHOLD)
    m = {
        "pairs": int(len(scores)),
        "images_with_no_face_detected": len(cache.failed),
        "accuracy_10fold_mean": float(np.mean(fold_acc)),
        "accuracy_10fold_std": float(np.std(fold_acc)),
        "roc_auc": float(auc),
        "tuned_threshold": final_thr,
        "FAR_at_tuned": far, "FRR_at_tuned": frr,
        "opencv_default_threshold": SFACE_DEFAULT_THRESHOLD,
        "accuracy_at_default": accuracy_at(scores, labels, SFACE_DEFAULT_THRESHOLD),
        "FAR_at_default": far_d, "FRR_at_default": frr_d,
        "security_threshold_FAR_0.1%": secure_thr,
        "FAR_at_security": far_frr(scores, labels, secure_thr)[0],
        "FRR_at_security": far_frr(scores, labels, secure_thr)[1],
        "TAR_at_FAR_1%": tar_at_far(scores, labels, 0.01),
        "TAR_at_FAR_0.1%": tar_at_far(scores, labels, 0.001),
    }

    # ---- plots
    fpr, tpr, _ = roc_curve(labels, scores)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"SFace (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="random guess")
    plt.xscale("log"); plt.xlim(1e-4, 1)
    plt.xlabel("False Accept Rate (log scale)"); plt.ylabel("True Accept Rate")
    plt.title("LFW verification ROC"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(out, "idea1_roc.png"), dpi=150); plt.close()

    plt.figure(figsize=(7, 4))
    plt.hist(scores[labels == 1], bins=60, alpha=.6, label="genuine (same person)")
    plt.hist(scores[labels == 0], bins=60, alpha=.6, label="impostor (different people)")
    plt.axvline(final_thr, color="k", ls="--", label=f"best-accuracy threshold {final_thr:.3f}")
    plt.axvline(secure_thr, color="r", ls="--", label=f"security threshold (FAR<=0.1%) {secure_thr:.3f}")
    plt.xlabel("cosine similarity"); plt.ylabel("number of pairs")
    plt.title("Score distributions on LFW"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out, "idea1_score_hist.png"), dpi=150); plt.close()
    return m


# ---------------------------------------------------------------- experiment B
def run_identification(people, cache, min_imgs, seed, out):
    rng = random.Random(seed)
    chosen = {p: imgs for p, imgs in people.items() if len(imgs) >= min_imgs}
    print(f"[B] Identification: {len(chosen)} people with >= {min_imgs} images")
    if len(chosen) < 2:
        print("    not enough people, skipping"); return None

    tr_x, tr_y, te_x, te_y, tr_g, te_g = [], [], [], [], [], []
    labels = []
    for p in sorted(chosen):
        imgs = chosen[p][:]; rng.shuffle(imgs)
        half = len(imgs) // 2
        tr = [q for q in imgs[:half] if cache.get(q) is not None]
        te = [q for q in imgs[half:] if cache.get(q) is not None]
        if not tr or not te:                 # need both a gallery and a probe
            continue
        lab = len(labels); labels.append(p)
        for q in tr:
            tr_x.append(cache.get(q)); tr_y.append(lab)
            tr_g.append(cv2.cvtColor(cache.aligned[q], cv2.COLOR_BGR2GRAY))
        for q in te:
            te_x.append(cache.get(q)); te_y.append(lab)
            te_g.append(cv2.cvtColor(cache.aligned[q], cv2.COLOR_BGR2GRAY))
    if len(labels) < 2:
        print("    not enough usable people, skipping"); return None
    tr_x, te_x = np.array(tr_x), np.array(te_x)
    tr_y, te_y = np.array(tr_y), np.array(te_y)

    # Deep: one "template" per person = mean of their training embeddings
    centroids = np.stack([tr_x[tr_y == c].mean(0) for c in range(len(labels))])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    pred = np.argmax(te_x @ centroids.T, axis=1)
    deep_acc = float(np.mean(pred == te_y))

    res = {"people": len(labels), "train_images": int(len(tr_y)),
           "test_images": int(len(te_y)), "sface_centroid_accuracy": deep_acc}

    # Classical baseline: LBPH (needs opencv-contrib-python)
    if hasattr(cv2, "face"):
        lbph = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8,
                                                  grid_x=8, grid_y=8)
        t0 = time.time()
        lbph.train(tr_g, tr_y.astype(np.int32))
        lp = np.array([lbph.predict(g)[0] for g in te_g])
        res["lbph_accuracy"] = float(np.mean(lp == te_y))
        res["lbph_train_predict_seconds"] = round(time.time() - t0, 1)
    else:
        res["lbph_accuracy"] = "skipped (install opencv-contrib-python)"

    # bar chart
    if isinstance(res["lbph_accuracy"], float):
        plt.figure(figsize=(5, 4))
        vals = [res["lbph_accuracy"] * 100, deep_acc * 100]
        bars = plt.bar(["LBPH\n(classical)", "SFace\n(deep CNN)"], vals,
                       color=["#999999", "#2a7ab9"])
        for b_, v in zip(bars, vals):
            plt.text(b_.get_x() + b_.get_width() / 2, v + 1, f"{v:.1f}%", ha="center")
        plt.ylim(0, 105); plt.ylabel("identification accuracy (%)")
        plt.title(f"LFW identification, {len(labels)} people")
        plt.tight_layout(); plt.savefig(os.path.join(out, "idea1_lbph_vs_sface.png"), dpi=150)
        plt.close()
    return res


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw_dir", default="data/lfw")
    ap.add_argument("--pairs", type=int, default=3000, help="genuine pairs (same number of impostor pairs)")
    ap.add_argument("--min_imgs", type=int, default=20, help="min images per person for experiment B")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    people = index_lfw(args.lfw_dir)
    n_img = sum(len(v) for v in people.values())
    print(f"LFW: {len(people)} people, {n_img} images")

    cache = EmbeddingCache()
    verif = run_verification(people, cache, args.pairs, args.seed, RESULTS_DIR)
    ident = run_identification(people, cache, args.min_imgs, args.seed, RESULTS_DIR)

    report = {"dataset": {"people": len(people), "images": n_img},
              "A_verification": verif, "B_identification": ident}
    with open(os.path.join(RESULTS_DIR, "idea1_metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "threshold.json"), "w") as f:
        json.dump({"threshold": verif["security_threshold_FAR_0.1%"],
                   "best_accuracy_threshold": verif["tuned_threshold"],
                   "note": "live system uses the security threshold (FAR <= 0.1%)"},
                  f, indent=2)

    print("\n================ RESULTS ================")
    print(json.dumps(report, indent=2))
    print(f"\nSaved plots + metrics to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
