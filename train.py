import json
import os
import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import (
    BatchNormalization,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Input,
)
from tensorflow.keras.models import Model

# ==============================================================================
# SETTINGS & PORTABLE PATHS
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_VAL_CSV = os.path.join(BASE_DIR, "dataset_train_val.csv")
TEST_CSV = os.path.join(BASE_DIR, "dataset_test.csv")
MODEL_OUTPUT_PATH = os.path.join(BASE_DIR, "cataract_model.h5")
CALIBRATION_PATH = os.path.join(BASE_DIR, "calibration.json")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")

IMG_SIZE = 224
BATCH_SIZE = 32
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# Explicit class mapping: Normal=0, Cataract=1 (Positive Class)
LABEL_MAPPING = {"normal": 0, "cataract": 1}
POSITIVE_CLASS = "cataract"


def load_dataset(csv_path):
    """Load image paths and labels from CSV with validation."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset CSV not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    images = []
    labels = []
    valid_indices = []

    for idx, row in df.iterrows():
        filepath = row["filepath"]
        # Handle relative or absolute paths
        if not os.path.isabs(filepath):
            filepath = os.path.join(BASE_DIR, filepath)

        if not os.path.exists(filepath):
            print(f"[WARNING] Image missing, skipping: {filepath}")
            continue

        img = cv2.imread(filepath)
        if img is None:
            print(f"[WARNING] Corrupted image, skipping: {filepath}")
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images.append(rgb.astype(np.float32))
        labels.append(LABEL_MAPPING[row["label"].lower()])
        valid_indices.append(idx)

    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.float32)
    df_valid = df.iloc[valid_indices].reset_index(drop=True)
    return df_valid, X, y


def build_head(input_dim=1280):
    """Classification head matching the project architecture."""
    inp = Input(shape=(input_dim,))
    x = BatchNormalization(name="batch_normalization")(inp)
    x = Dense(128, activation="relu", name="dense")(x)
    x = Dropout(0.4, name="dropout")(x)
    out = Dense(1, activation="sigmoid", name="dense_1")(x)
    return Model(inputs=inp, outputs=out, name="classification_head")


def main():
    print("=" * 60)
    print("CATARACT DETECTION - MODEL TRAINING & VALIDATION PIPELINE")
    print("=" * 60)

    # 1. Load Data
    print("\n[STEP 1] Loading clean train/validation and test datasets...")
    df_tv, X_tv, y_tv = load_dataset(TRAIN_VAL_CSV)
    df_test, X_test, y_test = load_dataset(TEST_CSV)
    print(f"Train/Val samples: {len(y_tv)} (Cataract: {int(np.sum(y_tv == 1))}, Normal: {int(np.sum(y_tv == 0))})")
    print(f"Held-out Test samples: {len(y_test)} (Cataract: {int(np.sum(y_test == 1))}, Normal: {int(np.sum(y_test == 0))})")

    # 2. Extract Features using Pre-trained EfficientNetB0
    print("\n[STEP 2] Extracting EfficientNetB0 feature representations...")
    base_model = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base_model.trainable = False

    feats_tv = base_model.predict(X_tv, batch_size=BATCH_SIZE, verbose=1)
    feats_test = base_model.predict(X_test, batch_size=BATCH_SIZE, verbose=1)

    # 3. 5-Fold Cross-Validation on Train/Val (Grouped to prevent patient/duplicate leakage)
    print("\n[STEP 3] Performing 5-Fold Stratified Group Cross-Validation...")
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_preds = np.zeros(len(y_tv))

    groups = df_tv["group_id"] if "group_id" in df_tv.columns else np.arange(len(df_tv))

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(feats_tv, y_tv, groups=groups)):
        X_tr, y_tr = feats_tv[train_idx], y_tv[train_idx]
        X_va, y_va = feats_tv[val_idx], y_tv[val_idx]

        clf = build_head(input_dim=1280)
        clf.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="binary_crossentropy",
        )

        n_neg = float(np.sum(y_tr == 0))
        n_pos = float(np.sum(y_tr == 1))
        cw = {0: 1.0, 1: n_neg / max(n_pos, 1.0)}

        clf.fit(X_tr, y_tr, epochs=40, batch_size=BATCH_SIZE, class_weight=cw, verbose=0)
        oof_preds[val_idx] = clf.predict(X_va, verbose=0).flatten()

    cv_auc = roc_auc_score(y_tv, oof_preds)
    print(f"Out-of-Fold Cross-Validation ROC-AUC: {cv_auc:.4f}")

    # 4. Platt Scaling Calibration on Out-of-Fold Validation Log-Odds
    print("\n[STEP 4] Fitting Platt Scaling (Logistic Calibration) on Validation Set...")
    eps = 1e-7
    oof_clipped = np.clip(oof_preds, eps, 1.0 - eps)
    oof_logits = np.log(oof_clipped / (1.0 - oof_clipped)).reshape(-1, 1)

    calibrator = LogisticRegression(C=1.0)
    calibrator.fit(oof_logits, y_tv)
    calib_coef = float(calibrator.coef_[0][0])
    calib_intercept = float(calibrator.intercept_[0])
    print(f"Platt Scaling Params -> Coef: {calib_coef:.4f}, Intercept: {calib_intercept:.4f}")

    oof_calibrated = calibrator.predict_proba(oof_logits)[:, 1]

    # 5. Optimal Threshold Selection on Validation Data
    print("\n[STEP 5] Selecting Optimal Classification Threshold on Validation Set...")
    fpr, tpr, thresholds = roc_curve(y_tv, oof_calibrated)
    youden_j = tpr - fpr
    best_idx = np.argmax(youden_j)
    optimal_threshold = float(thresholds[best_idx])
    val_sens = tpr[best_idx]
    val_spec = 1.0 - fpr[best_idx]
    print(f"Optimal Threshold (Youden's J): {optimal_threshold:.4f} (Val Sens: {val_sens:.3f}, Val Spec: {val_spec:.3f})")

    # Save calibration parameters
    calib_data = {
        "coef": calib_coef,
        "intercept": calib_intercept,
        "optimal_threshold": optimal_threshold,
        "positive_class": POSITIVE_CLASS,
    }
    with open(CALIBRATION_PATH, "w", encoding="utf-8") as f:
        json.dump(calib_data, f, indent=4)
    print(f"Saved calibration parameters to: {CALIBRATION_PATH}")

    # 6. Train Final Classifier Head on Full Train/Val Data
    print("\n[STEP 6] Training Final Classifier Head on Full Train/Val Data...")
    final_head = build_head(input_dim=1280)
    final_head.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
    )
    total_neg = float(np.sum(y_tv == 0))
    total_pos = float(np.sum(y_tv == 1))
    class_weight_final = {0: 1.0, 1: total_neg / max(total_pos, 1.0)}
    final_head.fit(
        feats_tv,
        y_tv,
        epochs=40,
        batch_size=BATCH_SIZE,
        class_weight=class_weight_final,
        verbose=1,
    )

    # 7. Assemble End-to-End EfficientNetB0 Model & Save
    print("\n[STEP 7] Assembling and saving full end-to-end EfficientNetB0 model...")
    # Base model with non-pooled top_activation for Grad-CAM compatibility
    full_base = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    full_base.trainable = False

    x = full_base.output
    gap = GlobalAveragePooling2D(name="global_average_pooling2d")(x)
    bn = BatchNormalization(name="batch_normalization")(gap)
    dense1 = Dense(128, activation="relu", name="dense")(bn)
    drop = Dropout(0.4, name="dropout")(dense1)
    out = Dense(1, activation="sigmoid", name="dense_1")(drop)

    full_model = Model(inputs=full_base.input, outputs=out, name="EfficientNetB0_Cataract")

    # Transfer trained head weights
    full_model.get_layer("batch_normalization").set_weights(
        final_head.get_layer("batch_normalization").get_weights()
    )
    full_model.get_layer("dense").set_weights(
        final_head.get_layer("dense").get_weights()
    )
    full_model.get_layer("dense_1").set_weights(
        final_head.get_layer("dense_1").get_weights()
    )

    full_model.save(MODEL_OUTPUT_PATH)
    print(f"Saved full model to: {MODEL_OUTPUT_PATH}")

    # 8. Evaluate on Held-Out Test Set (57 Images)
    print("\n[STEP 8] Evaluating on held-out test set...")
    raw_test_preds = full_model.predict(X_test, batch_size=BATCH_SIZE, verbose=1).flatten()

    # Apply calibration
    test_clipped = np.clip(raw_test_preds, eps, 1.0 - eps)
    test_logits = np.log(test_clipped / (1.0 - test_clipped))
    calib_test_logits = np.clip(calib_coef * test_logits + calib_intercept, -60.0, 60.0)
    calib_test_preds = 1.0 / (1.0 + np.exp(-calib_test_logits))

    pred_classes = (calib_test_preds >= optimal_threshold).astype(int)

    cm = confusion_matrix(y_test, pred_classes)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    balanced_acc = float((sensitivity + specificity) / 2.0)
    accuracy = float(accuracy_score(y_test, pred_classes))
    precision = float(precision_score(y_test, pred_classes, zero_division=0))
    f1 = float(f1_score(y_test, pred_classes, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, calib_test_preds))
    pr_auc = float(average_precision_score(y_test, calib_test_preds))

    metrics_data = {
        "dataset_test_total": int(len(y_test)),
        "cataract_count": int(np.sum(y_test == 1)),
        "normal_count": int(np.sum(y_test == 0)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "accuracy": accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1_score": f1,
        "balanced_accuracy": balanced_acc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "threshold": optimal_threshold,
        "positive_class": POSITIVE_CLASS,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=4)
    print(f"Saved evaluation metrics to: {METRICS_PATH}")

    print("\n" + "=" * 60)
    print("FINAL TEST EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Total Test Images: {len(y_test)}")
    print(f"Confusion Matrix (TN={tn}, FP={fp}, FN={fn}, TP={tp}):\n{cm}")
    print(f"Accuracy:            {accuracy * 100:.2f}%")
    print(f"Cataract Sensitivity: {sensitivity * 100:.2f}% ({tp}/{tp+fn} Cataract detected)")
    print(f"Cataract Specificity: {specificity * 100:.2f}% ({tn}/{tn+fp} Normal detected)")
    print(f"Cataract Precision:   {precision * 100:.2f}%")
    print(f"F1 Score:            {f1:.4f}")
    print(f"Balanced Accuracy:   {balanced_acc * 100:.2f}%")
    print(f"ROC-AUC:             {roc_auc:.4f}")
    print(f"PR-AUC:              {pr_auc:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
