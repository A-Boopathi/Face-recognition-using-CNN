"""
LEVEL 2 - MobileNetV2 Transfer Learning
Model Training Script
Run this in Google Colab after prepare_dataset_v2.py
"""

import os
import numpy as np
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    GlobalAveragePooling2D, Dense,
    Dropout, BatchNormalization, Input
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)

# ─────────────────────────────────────────
IMG_SIZE   = 96
BATCH_SIZE = 16
EPOCHS_1   = 30      # Phase 1: train head only
EPOCHS_2   = 20      # Phase 2: fine-tune
LR_1       = 0.001   # Phase 1 learning rate
LR_2       = 0.0001  # Phase 2 learning rate (10x smaller)
SAVE_PATH  = "models_level2"
# ─────────────────────────────────────────


def build_mobilenetv2(num_classes, img_size=96):
    """
    MobileNetV2 Transfer Learning Architecture
    ─────────────────────────────────────────────────────
    BACKBONE (frozen): MobileNetV2 pre-trained on ImageNet
      - 7 Inverted Residual Bottleneck blocks
      - Input: (96, 96, 3) normalized to [-1, 1]
      - Output: (3, 3, 1280) feature maps

    YOUR CUSTOM HEAD (trainable):
      - GlobalAveragePooling2D → 1280-dim vector
      - Dense 128 + BatchNorm + ReLU + Dropout(0.3)
      - Dense num_classes + Softmax
    ─────────────────────────────────────────────────────
    Total params    : ~3.5 million
    Trainable Phase1: ~50,000   (head only)
    Trainable Phase2: ~800,000  (head + last 20 backbone layers)
    """

    # Input layer
    inputs = Input(shape=(img_size, img_size, 3))

    # ── BACKBONE ─────────────────────────────────────────
    # Load MobileNetV2 pre-trained on ImageNet
    # include_top=False removes the ImageNet classification layer
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_tensor=inputs,
        alpha=1.0           # width multiplier — 1.0 = full size
    )

    # Freeze entire backbone for Phase 1
    base_model.trainable = False
    print(f"[INFO] MobileNetV2 backbone: {len(base_model.layers)} layers (frozen)")

    # ── YOUR CUSTOM HEAD ──────────────────────────────────
    x = base_model.output

    # GlobalAveragePooling: (3,3,1280) → (1280,)
    x = GlobalAveragePooling2D(name="global_avg_pool")(x)

    # Dense layer 1 — YOUR contribution
    x = Dense(128, name="fc1")(x)
    x = BatchNormalization(name="bn_fc1")(x)
    x = Dense(128, activation="relu", name="relu_fc1")(x)
    x = Dropout(0.3, name="dropout_fc1")(x)

    # Output layer — one neuron per person
    outputs = Dense(num_classes, activation="softmax", name="output")(x)

    # Build model
    model = Model(inputs=inputs, outputs=outputs, name="MobileNetV2_Transfer")

    return model, base_model


def unfreeze_for_finetuning(model, base_model, num_layers=20):
    """
    Phase 2: Unfreeze last N layers of backbone for fine-tuning
    This lets MobileNetV2 adapt its deep features to YOUR faces
    """
    # Unfreeze last num_layers layers
    base_model.trainable = True
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False

    trainable = sum(1 for l in model.layers if l.trainable)
    print(f"[INFO] Fine-tuning: {num_layers} backbone layers unfrozen")
    print(f"[INFO] Total trainable layers: {trainable}")

    return model


def plot_history(history, phase, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history["accuracy"],     label="Train")
    ax1.plot(history.history["val_accuracy"], label="Validation")
    ax1.set_title(f"Phase {phase} — Accuracy")
    ax1.set_xlabel("Epoch");  ax1.set_ylabel("Accuracy")
    ax1.legend()

    ax2.plot(history.history["loss"],     label="Train")
    ax2.plot(history.history["val_loss"], label="Validation")
    ax2.set_title(f"Phase {phase} — Loss")
    ax2.set_xlabel("Epoch");  ax2.set_ylabel("Loss")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(f"{save_path}/training_plot_phase{phase}.png")
    plt.show()
    print(f"[INFO] Phase {phase} plot saved")


# ── MAIN ────────────────────────────────────────────────────────────
print("=" * 55)
print("  LEVEL 2 — MobileNetV2 Transfer Learning")
print("=" * 55)

# Load data
print("\n[STEP 1] Loading prepared dataset...")
X_train = np.load(f"{SAVE_PATH}/X_train.npy")
X_val   = np.load(f"{SAVE_PATH}/X_val.npy")
y_train = np.load(f"{SAVE_PATH}/y_train.npy")
y_val   = np.load(f"{SAVE_PATH}/y_val.npy")
num_classes = int(np.load(f"{SAVE_PATH}/num_classes.npy")[0])

with open(f"{SAVE_PATH}/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

print(f"[INFO] X_train: {X_train.shape}")
print(f"[INFO] X_val:   {X_val.shape}")
print(f"[INFO] Classes: {le.classes_}")
print(f"[INFO] Pixel range: [{X_train.min():.1f}, {X_train.max():.1f}]")

# Build model
print("\n[STEP 2] Building MobileNetV2 Transfer Learning model...")
model, base_model = build_mobilenetv2(num_classes, IMG_SIZE)
model.summary()

print(f"\n[INFO] Total layers    : {len(model.layers)}")
print(f"[INFO] Backbone layers : {len(base_model.layers)}")


# ════════════════════════════════════════════════════════
# PHASE 1 — Train Custom Head Only (Backbone Frozen)
# ════════════════════════════════════════════════════════
print("\n" + "="*55)
print("  PHASE 1 — Training Custom Head (Backbone Frozen)")
print("="*55)
print(f"  Learning rate : {LR_1}")
print(f"  Max epochs    : {EPOCHS_1}")
print(f"  Batch size    : {BATCH_SIZE}\n")

model.compile(
    optimizer=Adam(learning_rate=LR_1),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks_1 = [
    EarlyStopping(
        monitor="val_accuracy",
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
        verbose=1
    ),
    ModelCheckpoint(
        filepath=f"{SAVE_PATH}/best_model_phase1.h5",
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
]

history1 = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=BATCH_SIZE,
    epochs=EPOCHS_1,
    callbacks=callbacks_1,
    verbose=1
)

loss1, acc1 = model.evaluate(X_val, y_val, verbose=0)
print(f"\n[PHASE 1 RESULTS]")
print(f"  Validation Accuracy : {acc1*100:.2f}%")
print(f"  Validation Loss     : {loss1:.4f}")

plot_history(history1, 1, SAVE_PATH)


# ════════════════════════════════════════════════════════
# PHASE 2 — Fine-tune Last 20 Backbone Layers
# ════════════════════════════════════════════════════════
print("\n" + "="*55)
print("  PHASE 2 — Fine-tuning (Unfreeze Last 20 Layers)")
print("="*55)
print(f"  Learning rate : {LR_2} (10x smaller than Phase 1)")
print(f"  Max epochs    : {EPOCHS_2}")
print(f"  Batch size    : {BATCH_SIZE}\n")

model = unfreeze_for_finetuning(model, base_model, num_layers=20)

# Recompile with smaller learning rate
model.compile(
    optimizer=Adam(learning_rate=LR_2),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks_2 = [
    EarlyStopping(
        monitor="val_accuracy",
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-7,
        verbose=1
    ),
    ModelCheckpoint(
        filepath=f"{SAVE_PATH}/best_model_level2.h5",
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
]

history2 = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=BATCH_SIZE,
    epochs=EPOCHS_2,
    callbacks=callbacks_2,
    verbose=1
)

loss2, acc2 = model.evaluate(X_val, y_val, verbose=0)
print(f"\n[PHASE 2 RESULTS]")
print(f"  Validation Accuracy : {acc2*100:.2f}%")
print(f"  Validation Loss     : {loss2:.4f}")

plot_history(history2, 2, SAVE_PATH)

# Save final model
model.save(f"{SAVE_PATH}/final_model_level2.h5")

print("\n" + "="*55)
print("  FINAL RESULTS SUMMARY")
print("="*55)
print(f"  Phase 1 Accuracy : {acc1*100:.2f}%  (head only)")
print(f"  Phase 2 Accuracy : {acc2*100:.2f}%  (fine-tuned)")
print(f"  Improvement      : +{(acc2-acc1)*100:.2f}%")
print(f"\n[DONE] Models saved to {SAVE_PATH}/")
print(f"       {os.listdir(SAVE_PATH)}")
