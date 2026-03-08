import os
import cv2
import numpy as np
from mtcnn import MTCNN
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tqdm import tqdm
import pickle
import tensorflow as tf


print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

DATASET_DIR = "genki4k"
IMG_SIZE = (300, 300)  # EfficientNet-B3 input size
OUTPUT_EMBEDDINGS = "genki4k_embeddings.pkl"

detector = MTCNN()

def align_and_crop_face(img_path, target_size=IMG_SIZE):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    faces = detector.detect_faces(img_rgb)
    if not faces:
        return None

    face = faces[0]  # If multiple faces, take the first one
    x, y, w, h = face['box']
    face_img = img_rgb[y:y+h, x:x+w]

    # alignment based on eye horizontal axis
    left_eye = face['keypoints']['left_eye']
    right_eye = face['keypoints']['right_eye']

    eyes_center = (int((left_eye[0]+right_eye[0])/2), int((left_eye[1]+right_eye[1])/2))
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    angle = np.degrees(np.arctan2(dy, dx))

    M = cv2.getRotationMatrix2D(eyes_center, angle, 1.0)
    aligned_face = cv2.warpAffine(face_img, M, (face_img.shape[1], face_img.shape[0]))

    aligned_face = cv2.resize(aligned_face, target_size)
    aligned_face = img_to_array(aligned_face) / 255.0
    return aligned_face

# --- Data Preprocessing ---
X = []
y = []

for cls in ["smile", "non_smile"]:
    cls_dir = os.path.join(DATASET_DIR, cls)
    for fname in tqdm(os.listdir(cls_dir), desc=f"Processing {cls}"):
        fpath = os.path.join(cls_dir, fname)
        face = align_and_crop_face(fpath)
        if face is not None:
            X.append(face)
            y.append(1 if cls == "smile" else 0)

X = np.array(X, dtype="float32")
y = to_categorical(np.array(y), num_classes=2)

# Save embeddings for later use
with open(OUTPUT_EMBEDDINGS, "wb") as f:
    pickle.dump((X, y), f)

print(f"Preprocessing done. Total faces: {len(X)}")