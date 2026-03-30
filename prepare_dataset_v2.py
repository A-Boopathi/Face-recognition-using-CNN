"""
LEVEL 2 - MobileNetV2 Dataset Preparation
FIXED VERSION: Splits raw images BEFORE augmentation
This gives realistic validation accuracy instead of 100%
"""

import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
import pickle

# ─────────────────────────────────────────
DATASET_PATH = "dataset"        # change to /content/dataset for Colab
IMG_SIZE     = 96
SAVE_PATH    = "models_level2"  # change to /content/models_level2 for Colab
# ─────────────────────────────────────────

os.makedirs(SAVE_PATH, exist_ok=True)


def load_images(dataset_path, img_size):
    images, labels = [], []
    persons = sorted([
        p for p in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, p))
    ])

    print(f"[INFO] Found {len(persons)} persons: {persons}")

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    for person in persons:
        person_path = os.path.join(dataset_path, person)
        img_files   = [
            f for f in os.listdir(person_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        print(f"  [{person}] Processing {len(img_files)} images...")

        loaded = 0
        for img_file in img_files:
            img_path = os.path.join(person_path, img_file)
            img      = cv2.imread(img_path)
            if img is None:
                continue

            gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
            )

            if len(faces) == 0:
                face_img = cv2.resize(img, (img_size, img_size))
            else:
                x, y, w, h = faces[0]
                pad = 15
                x1  = max(0, x-pad);  y1 = max(0, y-pad)
                x2  = min(img.shape[1], x+w+pad)
                y2  = min(img.shape[0], y+h+pad)
                face_img = cv2.resize(img[y1:y2, x1:x2], (img_size, img_size))

            # MobileNetV2 normalization [-1, 1]
            face_norm = (face_img.astype("float32") / 127.5) - 1.0
            images.append(face_norm)
            labels.append(person)
            loaded += 1

        print(f"  [{person}] Loaded {loaded} images")

    return np.array(images), np.array(labels)


def augment_images(images, labels):
    """Augment only training images — 8 versions per image"""
    aug_images, aug_labels = [], []

    for img, label in zip(images, labels):
        img_uint8 = ((img + 1.0) * 127.5).astype(np.uint8)

        # 1. Original
        aug_images.append(img);  aug_labels.append(label)

        # 2. Horizontal flip
        flipped = cv2.flip(img_uint8, 1)
        aug_images.append((flipped.astype("float32")/127.5)-1.0)
        aug_labels.append(label)

        # 3. Brightness +40
        bright = np.clip(img_uint8.astype(np.int32)+40, 0, 255).astype(np.uint8)
        aug_images.append((bright.astype("float32")/127.5)-1.0)
        aug_labels.append(label)

        # 4. Brightness -40
        dark = np.clip(img_uint8.astype(np.int32)-40, 0, 255).astype(np.uint8)
        aug_images.append((dark.astype("float32")/127.5)-1.0)
        aug_labels.append(label)

        # 5. Rotation +10
        h, w = img_uint8.shape[:2]
        M    = cv2.getRotationMatrix2D((w//2, h//2), 10, 1.0)
        rot  = cv2.warpAffine(img_uint8, M, (w, h))
        aug_images.append((rot.astype("float32")/127.5)-1.0)
        aug_labels.append(label)

        # 6. Rotation -10
        M2   = cv2.getRotationMatrix2D((w//2, h//2), -10, 1.0)
        rot2 = cv2.warpAffine(img_uint8, M2, (w, h))
        aug_images.append((rot2.astype("float32")/127.5)-1.0)
        aug_labels.append(label)

        # 7. Gaussian blur
        blurred = cv2.GaussianBlur(img_uint8, (3, 3), 0)
        aug_images.append((blurred.astype("float32")/127.5)-1.0)
        aug_labels.append(label)

        # 8. Flip + brightness
        flip_bright = np.clip(
            cv2.flip(img_uint8, 1).astype(np.int32)+20, 0, 255
        ).astype(np.uint8)
        aug_images.append((flip_bright.astype("float32")/127.5)-1.0)
        aug_labels.append(label)

    return np.array(aug_images), np.array(aug_labels)


# ── MAIN ────────────────────────────────────────────────────────────
print("=" * 55)
print("  LEVEL 2 — MobileNetV2 Dataset Preparation (FIXED)")
print("=" * 55)
print(f"\n[INFO] Image size: {IMG_SIZE}×{IMG_SIZE}")
print(f"[INFO] Pixel range: [-1, 1]")
print(f"[INFO] KEY FIX: Split BEFORE augmentation\n")

# Step 1: Load ALL raw images
print("[STEP 1] Loading raw images...")
images, labels = load_images(DATASET_PATH, IMG_SIZE)
print(f"[INFO] Total raw images loaded: {len(images)}")

if len(images) == 0:
    print("[ERROR] No images found!")
    exit(1)

# Step 2: Encode labels
le             = LabelEncoder()
labels_encoded = le.fit_transform(labels)
num_classes    = len(le.classes_)
print(f"\n[INFO] Classes ({num_classes}): {le.classes_}")

# Step 3: Split RAW images FIRST (before augmentation)
# This is the KEY FIX — validation uses only original photos
print("\n[STEP 2] Splitting RAW images (before augmentation)...")
X_raw_train, X_raw_val, y_raw_train, y_raw_val = train_test_split(
    images, labels_encoded,
    test_size=0.2,
    random_state=42,
    stratify=labels_encoded
)
print(f"[INFO] Raw train: {len(X_raw_train)} original photos")
print(f"[INFO] Raw val:   {len(X_raw_val)} original photos")
print(f"[INFO] Validation uses ONLY original unaugmented photos ✓")

# Step 4: Augment ONLY training data
print("\n[STEP 3] Augmenting TRAINING data only (8× per image)...")
y_raw_train_names = le.inverse_transform(y_raw_train)
X_aug, y_aug_names = augment_images(X_raw_train, y_raw_train_names)
y_aug_encoded      = le.transform(y_aug_names)
print(f"[INFO] After augmentation: {len(X_aug)} training images")

# Step 5: Convert to one-hot
y_train_onehot = to_categorical(y_aug_encoded,  num_classes)
y_val_onehot   = to_categorical(y_raw_val,      num_classes)

print(f"\n[SUMMARY]")
print(f"  Training images   : {len(X_aug)} (augmented)")
print(f"  Validation images : {len(X_raw_val)} (original only)")
print(f"  Classes           : {le.classes_}")
print(f"\n[WHY THIS FIXES 100% ACCURACY]")
print(f"  Old method: augmented copies in validation → model sees")
print(f"              similar images → inflated 100% accuracy")
print(f"  New method: validation = original photos only → realistic")
print(f"              accuracy of 92-97% expected")

# Step 6: Save
np.save(f"{SAVE_PATH}/X_train.npy",     X_aug)
np.save(f"{SAVE_PATH}/X_val.npy",       X_raw_val)
np.save(f"{SAVE_PATH}/y_train.npy",     y_train_onehot)
np.save(f"{SAVE_PATH}/y_val.npy",       y_val_onehot)
np.save(f"{SAVE_PATH}/num_classes.npy", np.array([num_classes]))

with open(f"{SAVE_PATH}/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print(f"\n[DONE] Saved to {SAVE_PATH}/")
print(f"       Files: {os.listdir(SAVE_PATH)}")
