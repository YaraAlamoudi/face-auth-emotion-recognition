"""
idea2_train_emotion_cnn.py - IDEA 2 (Emotion recognition): TRAIN + EVALUATE a CNN

Dataset: FER-2013 (Kaggle: msambare/fer2013)
    48x48 grayscale faces, 7 classes:
    angry, disgust, fear, happy, neutral, sad, surprise
    train/ = 28,709 images   test/ = 7,178 images
Folder layout expected:
    data/fer2013/train/<class>/*.jpg
    data/fer2013/test/<class>/*.jpg

What it does:
  1. loads images straight from folders (labels = folder names)
  2. splits 10% of train as VALIDATION (to tune/stop training; test is
     only touched once at the very end)
  3. builds a 4-block CNN with BatchNorm + Dropout + data augmentation
  4. uses class weights because "disgust" has only ~436 training images
  5. trains with Adam + ReduceLROnPlateau + EarlyStopping, keeps best model
  6. evaluates on the test set: accuracy, per-class precision/recall/F1,
     confusion matrix, training curves -> results/

Run (GPU recommended - Google Colab / Kaggle notebook, ~20-30 min):
    python idea2_train_emotion_cnn.py --data_dir data/fer2013 --epochs 60
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_SIZE = 48
SEED = 42


def load_data(data_dir, batch):
    common = dict(color_mode="grayscale", image_size=(IMG_SIZE, IMG_SIZE),
                  batch_size=batch, label_mode="int", seed=SEED)
    train = keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "train"), validation_split=0.1, subset="training", **common)
    val = keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "train"), validation_split=0.1, subset="validation", **common)
    test = keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "test"), shuffle=False, **common)
    return train, val, test, train.class_names


def build_model(n_classes):
    # Data augmentation: only active during training (Keras turns it off
    # automatically at prediction time). Creates "new" variations of faces so
    # the network does not memorise the training images (less overfitting).
    augment = keras.Sequential([
        layers.RandomFlip("horizontal"),       # a smile is a smile mirrored
        layers.RandomRotation(0.05),           # +-18 degrees head tilt
        layers.RandomZoom(0.1),
        layers.RandomTranslation(0.1, 0.1),
    ], name="augmentation")

    def block(x, filters, drop):
        # two 3x3 convs see a 5x5 area with fewer weights than one 5x5 conv
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)   # stable, faster training
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(2)(x)            # halve size: 48->24->12->6->3
        return layers.Dropout(drop)(x)

    inp = keras.Input((IMG_SIZE, IMG_SIZE, 1))
    x = augment(inp)
    x = layers.Rescaling(1.0 / 255)(x)           # pixels 0..255 -> 0..1, INSIDE
    x = block(x, 32, 0.25)                       # the model so the live demo
    x = block(x, 64, 0.25)                       # can't forget to do it
    x = block(x, 128, 0.3)
    x = block(x, 256, 0.3)
    x = layers.Flatten()(x)                      # 3*3*256 = 2304 features
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)  # 7 probabilities
    return keras.Model(inp, out, name="emotion_cnn")


def plot_history(h, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h["accuracy"], label="train"); ax[0].plot(h["val_accuracy"], label="validation")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(h["loss"], label="train"); ax[1].plot(h["val_loss"], label="validation")
    ax[1].set_title("Loss"); ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(out, "idea2_training_curves.png"), dpi=150); plt.close()


def plot_confusion(cm, names, out):
    cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    plt.figure(figsize=(7, 6))
    plt.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(label="fraction of true class")
    plt.xticks(range(len(names)), names, rotation=45, ha="right")
    plt.yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            plt.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                     color="white" if cmn[i, j] > .5 else "black", fontsize=8)
    plt.xlabel("predicted"); plt.ylabel("true"); plt.title("FER-2013 test confusion matrix")
    plt.tight_layout(); plt.savefig(os.path.join(out, "idea2_confusion_matrix.png"), dpi=150); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/fer2013")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    tf.random.set_seed(SEED); np.random.seed(SEED)
    models_dir = os.path.join(HERE, "models"); results = os.path.join(HERE, "results")
    os.makedirs(models_dir, exist_ok=True); os.makedirs(results, exist_ok=True)

    train, val, test, names = load_data(args.data_dir, args.batch)
    print("Classes:", names)

    # ---- class weights: rare classes count more in the loss
    y_train = np.concatenate([y.numpy() for _, y in train])
    cw = compute_class_weight("balanced", classes=np.arange(len(names)), y=y_train)
    class_weight = {i: float(w) for i, w in enumerate(cw)}
    counts = np.bincount(y_train, minlength=len(names))
    print("Train counts:", dict(zip(names, counts.tolist())))
    print("Class weights:", {names[i]: round(w, 2) for i, w in class_weight.items()})

    AUTOTUNE = tf.data.AUTOTUNE
    train = train.cache().shuffle(2000, seed=SEED).prefetch(AUTOTUNE)
    val = val.cache().prefetch(AUTOTUNE)
    test = test.cache().prefetch(AUTOTUNE)

    model = build_model(len(names))
    model.summary()
    model.compile(optimizer=keras.optimizers.Adam(args.lr),
                  loss="sparse_categorical_crossentropy",   # labels are integers
                  metrics=["accuracy"])

    best_path = os.path.join(models_dir, "emotion_cnn.keras")
    callbacks = [
        keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=1),
        keras.callbacks.CSVLogger(os.path.join(results, "idea2_training_log.csv")),
    ]
    hist = model.fit(train, validation_data=val, epochs=args.epochs,
                     class_weight=class_weight, callbacks=callbacks)
    plot_history(hist.history, results)

    # ---- final, one-time evaluation on the untouched TEST set
    best = keras.models.load_model(best_path)
    probs = best.predict(test, verbose=0)
    y_pred = probs.argmax(1)
    y_true = np.concatenate([y.numpy() for _, y in test])
    acc = float(np.mean(y_pred == y_true))
    rep = classification_report(y_true, y_pred, target_names=names, digits=3, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(names)))
    plot_confusion(cm, names, results)
    print("\nTEST ACCURACY: %.2f%%\n" % (acc * 100)); print(rep)

    with open(os.path.join(results, "idea2_classification_report.txt"), "w") as f:
        f.write(f"Test accuracy: {acc * 100:.2f}%\n\n{rep}")
    with open(os.path.join(results, "idea2_metrics.json"), "w") as f:
        json.dump({"test_accuracy": acc, "epochs_run": len(hist.history["loss"]),
                   "best_val_accuracy": float(max(hist.history["val_accuracy"])),
                   "params": int(best.count_params()),
                   "class_counts_train": dict(zip(names, counts.tolist())),
                   "class_weights": {names[i]: w for i, w in class_weight.items()}}, f, indent=2)
    with open(os.path.join(models_dir, "emotion_labels.json"), "w") as f:
        json.dump(names, f)
    print("Saved model to", best_path)


if __name__ == "__main__":
    main()
