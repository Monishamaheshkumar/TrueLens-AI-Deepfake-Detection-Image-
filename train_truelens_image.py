#!/usr/bin/env python3
"""
train_truelens_image.py

Train an image deepfake detector (Real vs Fake) using transfer learning (Xception).
Produces a saved Keras model and evaluation report.

Usage:
    python train_truelens_image.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import datetime
import itertools
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import Xception
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import pandas as pd 
DATA_DIR = "dataset"                
IMG_SIZE = (224, 224)       
BATCH_SIZE = 16
EPOCHS = 12
MODEL_DIR = "models"
RESULTS_DIR = "results"
SEED = 42
LR = 1e-4
# -----------------------------------------------------------------------

tf.random.set_seed(SEED)
np.random.seed(SEED)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ----------------------------- Data Generators -----------------------------
print(">> Preparing data generators...")

train_datagen = ImageDataGenerator(
    rescale=1.0/255.0,
    rotation_range=20,
    width_shift_range=0.06,
    height_shift_range=0.06,
    shear_range=0.06,
    zoom_range=0.08,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2  # 20% for validation
)

train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training',
    shuffle=True,
    seed=SEED
)

val_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    shuffle=False,
    seed=SEED
)

# compute steps
steps_per_epoch = int(np.ceil(train_generator.samples / BATCH_SIZE))
validation_steps = int(np.ceil(val_generator.samples / BATCH_SIZE))

print(f"Training samples: {train_generator.samples}, Validation samples: {val_generator.samples}")
print(f"Steps per epoch: {steps_per_epoch}, Validation steps: {validation_steps}")

# ----------------------------- Build Model -----------------------------
print(">> Building model (Xception backbone with classification head)...")

# Load Xception base
base_model = Xception(weights='imagenet', include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
base_model.trainable = False  # freeze initially

inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(512, activation='relu')(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation='sigmoid')(x)

model = models.Model(inputs, outputs, name="truelens_xception")
model.compile(
    optimizer=optimizers.Adam(learning_rate=LR),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ----------------------------- Callbacks -----------------------------
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
checkpoint_path = os.path.join(MODEL_DIR, f"truelens_xception_{timestamp}.h5")

callbacks = [
    ModelCheckpoint(checkpoint_path, monitor='val_loss', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1, min_lr=1e-7)
]

# ----------------------------- Training -----------------------------
print(">> Starting training...")
history = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    epochs=EPOCHS,
    validation_data=val_generator,
    validation_steps=validation_steps,
    callbacks=callbacks
)

# After initial training, optionally unfreeze some layers and fine-tune
print(">> Fine-tuning: unfreezing the last Xception blocks for a few epochs...")

base_model.trainable = True
# freeze earlier layers, unfreeze last blocks
fine_tune_at = int(len(base_model.layers) * 0.8)  # unfreeze last 20%
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False
for layer in base_model.layers[fine_tune_at:]:
    layer.trainable = True

model.compile(
    optimizer=optimizers.Adam(learning_rate=LR/10),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

fine_tune_epochs = 6
total_epochs = EPOCHS + fine_tune_epochs

history_fine = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    epochs=total_epochs,
    initial_epoch=history.epoch[-1] + 1,
    validation_data=val_generator,
    validation_steps=validation_steps,
    callbacks=callbacks
)

# ----------------------------- Save Final Model -----------------------------
final_model_path = os.path.join(MODEL_DIR, "truelens_image_model_final.h5")
model.save(final_model_path)
print(f"✅ Final model saved to: {final_model_path}")

# ----------------------------- Evaluation on Validation Set -----------------------------
print(">> Running evaluation on validation set and generating reports...")

# Build arrays of ground truth and predictions
val_generator.reset()
y_true = val_generator.classes  # ground truth labels
filenames = val_generator.filenames

# Predict probabilities (ensure using model.predict with appropriate steps)
probs = model.predict(val_generator, steps=validation_steps, verbose=1)
# probs may be longer/shorter depending on generator - take first len(y_true)
probs = probs.ravel()[:len(y_true)]
y_pred = (probs >= 0.5).astype(int)

# Metrics
acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, zero_division=0)
rec = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
try:
    auc = roc_auc_score(y_true, probs)
except ValueError:
    auc = float('nan')

cm = confusion_matrix(y_true, y_pred)
report = classification_report(y_true, y_pred, target_names=list(val_generator.class_indices.keys()))

print("Validation Accuracy: {:.4f}".format(acc))
print("Precision: {:.4f}".format(prec))
print("Recall: {:.4f}".format(rec))
print("F1-score: {:.4f}".format(f1))
print("ROC-AUC: {:.4f}".format(auc))
print("Confusion Matrix:\n", cm)
print("Classification Report:\n", report)

# Save detailed CSV of predictions
results_df = pd.DataFrame({
    "filename": filenames,
    "true_label": y_true,
    "pred_prob": probs,
    "pred_label": y_pred
})
results_csv = os.path.join(RESULTS_DIR, f"validation_results_{timestamp}.csv")
results_df.to_csv(results_csv, index=False)
print(f"✅ Saved validation predictions to: {results_csv}")

# Save summary metrics
summary = {
    "accuracy": acc,
    "precision": prec,
    "recall": rec,
    "f1_score": f1,
    "roc_auc": auc,
    "confusion_matrix": cm.tolist()
}
summary_csv = os.path.join(RESULTS_DIR, f"summary_{timestamp}.csv")
pd.DataFrame([summary]).to_csv(summary_csv, index=False)
print(f"✅ Saved summary metrics to: {summary_csv}")

# ----------------------------- Plot Training Curves -----------------------------
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history.get('loss', []) + history_fine.history.get('loss', []), label='train_loss')
plt.plot(history.history.get('val_loss', []) + history_fine.history.get('val_loss', []), label='val_loss')
plt.legend(); plt.title('Loss')

plt.subplot(1,2,2)
plt.plot(history.history.get('accuracy', []) + history_fine.history.get('accuracy', []), label='train_acc')
plt.plot(history.history.get('val_accuracy', []) + history_fine.history.get('val_accuracy', []), label='val_acc')
plt.legend(); plt.title('Accuracy')

plot_path = os.path.join(RESULTS_DIR, f"training_plot_{timestamp}.png")
plt.savefig(plot_path)
print(f"✅ Saved training curves to: {plot_path}")
plt.close()

print(">> Training and evaluation complete.")
