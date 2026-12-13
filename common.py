"""
common.py - Shared building blocks used by BOTH ideas.

Both of our ideas start the same way: find the face in the image.
So the face detector lives here once, and both ideas import it.

  * FaceDetector  -> OpenCV YuNet (cv2.FaceDetectorYN): finds faces + 5 landmarks
  * FaceEmbedder  -> OpenCV SFace (cv2.FaceRecognizerSF): turns a face into a
                     128-number "face fingerprint" (embedding) for Idea 1
  * small drawing helpers used by the live demos
"""
import os
import cv2
import numpy as np

# ---------------------------------------------------------------- paths
ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")
YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")

# Default cosine-similarity threshold suggested by OpenCV for SFace.
# We do NOT just trust it: idea1_evaluate_lfw.py re-tunes it on LFW and saves
# the tuned value to results/threshold.json, which the demos load if present.
SFACE_DEFAULT_THRESHOLD = 0.363


def _check_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found: {path}\nRun:  python download_models.py")


# ---------------------------------------------------------------- detection
class FaceDetector:
    """Wrapper around OpenCV's YuNet face detector.

    Each detected face is a row of 15 numbers:
        x, y, w, h,                      -> bounding box
        right-eye x,y, left-eye x,y,     -> 5 facial landmarks
        nose x,y, mouth-right x,y, mouth-left x,y
        score                            -> detector confidence (0..1)
    """

    def __init__(self, score_threshold=0.8, nms_threshold=0.3, top_k=5000):
        _check_model(YUNET_PATH)
        # (320, 320) is only a placeholder; we set the real size per image.
        self.detector = cv2.FaceDetectorYN.create(
            YUNET_PATH, "", (320, 320), score_threshold, nms_threshold, top_k)

    def detect(self, image_bgr):
        h, w = image_bgr.shape[:2]
        self.detector.setInputSize((w, h))      # YuNet needs the exact size
        _, faces = self.detector.detect(image_bgr)
        if faces is None:
            return np.empty((0, 15), dtype=np.float32)
        return faces

    @staticmethod
    def largest(faces):
        """Return the biggest face (closest person to the camera) or None."""
        if len(faces) == 0:
            return None
        areas = faces[:, 2] * faces[:, 3]
        return faces[int(np.argmax(areas))]

    @staticmethod
    def most_central(faces, image_shape):
        """Return the face whose centre is closest to the image centre.
        LFW images are centred on the target person, so this picks the right
        face when a photo contains several people."""
        if len(faces) == 0:
            return None
        h, w = image_shape[:2]
        cx = faces[:, 0] + faces[:, 2] / 2
        cy = faces[:, 1] + faces[:, 3] / 2
        d = (cx - w / 2) ** 2 + (cy - h / 2) ** 2
        return faces[int(np.argmin(d))]


# ---------------------------------------------------------------- recognition
class FaceEmbedder:
    """Wrapper around OpenCV's SFace recognizer.

    1. alignCrop(): uses the 5 landmarks to rotate/scale the face so the eyes
       are always in the same place -> 112x112 aligned face.
    2. feature():  runs the CNN -> 128-D embedding.
    3. We L2-normalise it (length = 1), so cosine similarity = dot product.
    """

    def __init__(self):
        _check_model(SFACE_PATH)
        self.recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")

    def align(self, image_bgr, face_row):
        return self.recognizer.alignCrop(image_bgr, face_row)

    def embed_aligned(self, aligned_bgr):
        feat = self.recognizer.feature(aligned_bgr).flatten().astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-10)

    def embed(self, image_bgr, face_row):
        return self.embed_aligned(self.align(image_bgr, face_row))


def cosine_similarity(a, b):
    """Both vectors are already unit length, so cosine = dot product.
    1.0 = identical direction (same person), ~0 = unrelated."""
    return float(np.dot(a, b))


# ---------------------------------------------------------------- face crop
def crop_face(image, face_row, margin=0.15):
    """Crop a face box with a small margin, clipped to the image borders."""
    x, y, w, h = face_row[:4]
    mx, my = w * margin, h * margin
    x1 = int(max(0, x - mx)); y1 = int(max(0, y - my))
    x2 = int(min(image.shape[1], x + w + mx)); y2 = int(min(image.shape[0], y + h + my))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


# ---------------------------------------------------------------- drawing
GREEN = (0, 200, 0)
RED = (0, 0, 230)
YELLOW = (0, 220, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def draw_box(img, face_row, color, label=None):
    x, y, w, h = [int(v) for v in face_row[:4]]
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y0 = max(y, th + 8)
        cv2.rectangle(img, (x, y0 - th - 8), (x + tw + 6, y0), color, -1)
        cv2.putText(img, label, (x + 3, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, WHITE, 2, cv2.LINE_AA)


def draw_landmarks(img, face_row, color=YELLOW):
    for i in range(5):
        px, py = int(face_row[4 + 2 * i]), int(face_row[5 + 2 * i])
        cv2.circle(img, (px, py), 2, color, -1, cv2.LINE_AA)


def draw_banner(img, text, color):
    """Full-width status banner at the top of the frame."""
    cv2.rectangle(img, (0, 0), (img.shape[1], 40), color, -1)
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2,
                cv2.LINE_AA)


def draw_footer(img, text):
    h = img.shape[0]
    cv2.rectangle(img, (0, h - 28), (img.shape[1], h), BLACK, -1)
    cv2.putText(img, text, (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1,
                cv2.LINE_AA)


def open_camera(index=0):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {index}. Try --camera 1")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def save_screenshot(frame, prefix):
    import time
    os.makedirs(os.path.join(ROOT, "screenshots"), exist_ok=True)
    path = os.path.join(ROOT, "screenshots", f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}.png")
    cv2.imwrite(path, frame)
    print("Saved screenshot:", path)
    return path
