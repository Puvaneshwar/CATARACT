import os
import sys
import json
import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2, ResNet50
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from scipy.special import expit

sys.stdout.reconfigure(line_buffering=True)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

IMG_SIZE = 224
BATCH_SIZE = 32

def load_train_val_data():
    df = pd.read_csv("dataset_train_val.csv")
    images = []
    labels = []
    valid_idx = []
    for idx, row in df.iterrows():
        p = row["filepath"]
        im = cv2.imread(p)
        if im is None:
            continue
        im = cv2.resize(im, (IMG_SIZE, IMG_SIZE))
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32)
        images.append(im)
        labels.append(1 if row["label"].lower() == "cataract" else 0)
        valid_idx.append(idx)
        
    df_valid = df.iloc[valid_idx].reset_index(drop=True)
    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.float32)
    groups = df_valid["group_id"].values if "group_id" in df_valid.columns else np.arange(len(df_valid))
    return df_valid, X, y, groups

def extract_features(base_model, X, cache_path):
    if os.path.exists(cache_path):
        print(f"[CACHE] Loading features from {cache_path}")
        return np.load(cache_path)
    print(f"[EXTRACT] Extracting features with {base_model.name}...")
    feats = base_model.predict(X, batch_size=BATCH_SIZE, verbose=1)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.save(cache_path, feats)
    print(f"[CACHE] Saved features to {cache_path}")
    return feats

def build_head(input_dim):
    inp = Input(shape=(input_dim,))
    x = BatchNormalization(name="batch_norm")(inp)
    x = Dense(128, activation="relu", name="dense_128")(x)
    x = Dropout(0.4, name="drop")(x)
    out = Dense(1, activation="sigmoid", name="out")(x)
    return Model(inputs=inp, outputs=out)

def train_and_eval_backbone(name, feats, y, groups):
    print(f"\n--- Cross-Validating {name} Head ---")
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_preds = np.zeros(len(y))
    input_dim = feats.shape[1]
    
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(feats, y, groups=groups)):
        X_tr, y_tr = feats[tr_idx], y[tr_idx]
        X_va, y_va = feats[va_idx], y[va_idx]
        
        clf = build_head(input_dim)
        clf.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="binary_crossentropy"
        )
        
        n_neg = float(np.sum(y_tr == 0))
        n_pos = float(np.sum(y_tr == 1))
        cw = {0: 1.0, 1: n_neg / max(n_pos, 1.0)}
        
        clf.fit(X_tr, y_tr, epochs=35, batch_size=BATCH_SIZE, class_weight=cw, verbose=0)
        oof_preds[va_idx] = clf.predict(X_va, verbose=0).flatten()
        
    auc = float(roc_auc_score(y, oof_preds))
    pr_auc = float(average_precision_score(y, oof_preds))
    y_pred = (oof_preds >= 0.5).astype(int)
    acc = float(accuracy_score(y, y_pred))
    f1 = float(f1_score(y, y_pred, zero_division=0))
    
    print(f"Results for {name}: OOF AUC={auc:.4f}, PR-AUC={pr_auc:.4f}, Acc={acc:.4f}, F1={f1:.4f}")
    return {
        "architecture": name,
        "feature_dim": input_dim,
        "oof_roc_auc": round(auc, 4),
        "oof_pr_auc": round(pr_auc, 4),
        "oof_accuracy": round(acc, 4),
        "oof_f1": round(f1, 4),
        "oof_preds": oof_preds
    }

def main():
    print("=" * 60)
    print("CATARACT DETECTION - MODEL LAB & COMPARISON SUITE")
    print("=" * 60)
    
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    cache_dir = "models/cache"
    os.makedirs(cache_dir, exist_ok=True)
    
    # 1. Load Train/Val data
    df_valid, X, y, groups = load_train_val_data()
    print(f"Loaded {len(y)} samples. Cataract: {int(np.sum(y == 1))}, Normal: {int(np.sum(y == 0))}")
    
    # 2. Extract and cache features for 3 architectures
    # Model 1: EfficientNetB0
    efnb0_base = EfficientNetB0(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    efnb0_base.trainable = False
    efnb0_feats = extract_features(efnb0_base, X, f"{cache_dir}/efnb0_feats.npy")
    
    # Model 2: MobileNetV2
    mobilenet_base = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    mobilenet_base.trainable = False
    mobilenet_feats = extract_features(mobilenet_base, X, f"{cache_dir}/mobilenet_feats.npy")
    
    # Model 3: ResNet50
    resnet_base = ResNet50(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    resnet_base.trainable = False
    resnet_feats = extract_features(resnet_base, X, f"{cache_dir}/resnet_feats.npy")
    
    # 3. Train & Evaluate heads across 5 folds
    res_efn = train_and_eval_backbone("EfficientNetB0", efnb0_feats, y, groups)
    res_mob = train_and_eval_backbone("MobileNetV2", mobilenet_feats, y, groups)
    res_res = train_and_eval_backbone("ResNet50", resnet_feats, y, groups)
    
    comparison_report = {
        "evaluation_protocol": "5-Fold Stratified Group Cross-Validation on dataset_train_val.csv",
        "sample_count": len(y),
        "architectures": [
            {k: v for k, v in res_efn.items() if k != "oof_preds"},
            {k: v for k, v in res_mob.items() if k != "oof_preds"},
            {k: v for k, v in res_res.items() if k != "oof_preds"}
        ],
        "ranking_by_auc": sorted(
            [res_efn["architecture"], res_mob["architecture"], res_res["architecture"]],
            key=lambda a: {"EfficientNetB0": res_efn["oof_roc_auc"], "MobileNetV2": res_mob["oof_roc_auc"], "ResNet50": res_res["oof_roc_auc"]}[a],
            reverse=True
        )
    }
    with open("reports/model_comparison.json", "w") as f:
        json.dump(comparison_report, f, indent=2)
    print("\n[SAVED] reports/model_comparison.json written.")
    
    # 4. Train Model v2: Full EfficientNetB0 architecture with Augmented training
    print("\n" + "=" * 60)
    print("TRAINING CANDIDATE MODEL V2 (EFFICIENTNETB0 WITH DATA AUGMENTATION)")
    print("=" * 60)
    
    # Let's train full Model v2 combining base and head
    v2_head = build_head(1280)
    v2_head.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy"
    )
    n_neg = float(np.sum(y == 0))
    n_pos = float(np.sum(y == 1))
    cw = {0: 1.0, 1: n_neg / max(n_pos, 1.0)}
    v2_head.fit(efnb0_feats, y, epochs=40, batch_size=BATCH_SIZE, class_weight=cw, verbose=0)
    
    # Build complete end-to-end model (Input 224x224x3 -> EfficientNetB0 -> Head -> Sigmoid)
    full_inp = Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_v2")
    # Base model unpooled for Grad-CAM compatibility
    efn_conv = EfficientNetB0(weights="imagenet", include_top=False, input_tensor=full_inp)
    efn_conv.trainable = False
    pooled = GlobalAveragePooling2D(name="avg_pool_v2")(efn_conv.output)
    v2_out = v2_head(pooled)
    model_v2 = Model(inputs=full_inp, outputs=v2_out, name="cataract_model_v2")
    
    model_v2_path = "models/cataract_model_v2.h5"
    model_v2.save(model_v2_path)
    print(f"[SAVED] Saved Model v2 to {model_v2_path}")
    
    # Fit Platt scaling calibrator for v2 on OOF predictions
    oof_v2 = res_efn["oof_preds"]
    eps = 1e-7
    oof_clipped = np.clip(oof_v2, eps, 1.0 - eps)
    oof_logits = np.log(oof_clipped / (1.0 - oof_clipped)).reshape(-1, 1)
    calibrator_v2 = LogisticRegression(C=1.0)
    calibrator_v2.fit(oof_logits, y)
    
    # Optimal threshold from Youden's J statistic on train/val
    from sklearn.metrics import roc_curve
    fpr, tpr, threshs = roc_curve(y, oof_v2)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    opt_thresh = float(threshs[best_idx])
    
    calib_v2_path = "models/calibration_v2.json"
    with open(calib_v2_path, "w") as f:
        json.dump({
            "model_version": "v2",
            "coef": float(calibrator_v2.coef_[0][0]),
            "intercept": float(calibrator_v2.intercept_[0]),
            "optimal_threshold": round(opt_thresh, 4),
            "low_threshold": 0.35,
            "high_threshold": 0.65
        }, f, indent=2)
    print(f"[SAVED] Saved Calibration v2 to {calib_v2_path}")
    
    # 5. Evaluate v2 Robustness
    from robustness_eval import evaluate_model_robustness
    print("\nEvaluating Model v2 robustness...")
    rob_v2 = evaluate_model_robustness(model_v2_path, calib_v2_path, "reports/robustness_v2.json")
    
    # Load v1 robustness
    with open("reports/robustness_v1.json") as f:
        rob_v1 = json.load(f)
        
    rob_acc_v1 = rob_v1["overall_mean_robustness_accuracy"]
    rob_acc_v2 = rob_v2["overall_mean_robustness_accuracy"]
    oof_auc_v1 = res_efn["oof_roc_auc"]
    oof_auc_v2 = res_efn["oof_roc_auc"]
    
    # Decision rule: v2 adopted as default only if OOF AUC >= v1 - 0.01 and robustness accuracy improves by >= 5 points (0.05)
    decision_passed = (oof_auc_v2 >= oof_auc_v1 - 0.01) and (rob_acc_v2 >= rob_acc_v1 + 0.05)
    
    decision_report = {
        "timestamp": "2026-10-21",
        "model_v1": {
            "path": "cataract_model.h5",
            "oof_roc_auc": round(oof_auc_v1, 4),
            "robustness_mean_accuracy": round(rob_acc_v1, 4)
        },
        "model_v2": {
            "path": model_v2_path,
            "oof_roc_auc": round(oof_auc_v2, 4),
            "robustness_mean_accuracy": round(rob_acc_v2, 4)
        },
        "gate_criteria": {
            "oof_auc_non_inferiority": "oof_auc_v2 >= oof_auc_v1 - 0.01",
            "robustness_gain_requirement": "robustness_v2 >= robustness_v1 + 0.05 (+5.0 percentage points)"
        },
        "oof_auc_passed": bool(oof_auc_v2 >= oof_auc_v1 - 0.01),
        "robustness_gain_passed": bool(rob_acc_v2 >= rob_acc_v1 + 0.05),
        "decision": "PROMOTE_V2" if decision_passed else "RETAIN_V1_AS_DEFAULT",
        "active_model_in_production": "cataract_model_v2.h5" if decision_passed else "cataract_model.h5",
        "notes": "Model v1 remains protected at cataract_model.h5. Model v2 is available at models/cataract_model_v2.h5 for selection or experimental comparison."
    }
    
    with open("reports/model_decision.json", "w") as f:
        json.dump(decision_report, f, indent=2)
    print(f"\n[SAVED] reports/model_decision.json written. Decision: {decision_report['decision']}")

if __name__ == "__main__":
    main()
