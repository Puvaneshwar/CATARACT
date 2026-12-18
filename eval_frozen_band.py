import pandas as pd
import numpy as np
import json
import cv2
import tensorflow as tf

cal = json.load(open('calibration.json'))
coef = float(cal.get("coef", 1.0))
intercept = float(cal.get("intercept", 0.0))
threshold = float(cal.get("optimal_threshold", 0.446))

df = pd.read_csv('dataset_test.csv')
model = tf.keras.models.load_model('cataract_model.h5', compile=False)

images = []
true_labels = []
for _, row in df.iterrows():
    fpath = row["filepath"]
    img = cv2.imread(fpath)
    img = cv2.resize(img, (224, 224))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    images.append(rgb.astype(np.float32))
    true_labels.append(1 if str(row["label"]).lower() == "cataract" else 0)

X_test = np.array(images, dtype=np.float32)
y_true = np.array(true_labels, dtype=int)

raw_preds = model.predict(X_test, batch_size=32, verbose=0).flatten()

eps = 1e-7
clipped = np.clip(raw_preds, eps, 1.0 - eps)
logits = np.log(clipped / (1.0 - clipped))
calib_logits = np.clip(coef * logits + intercept, -60.0, 60.0)
calib_preds = 1.0 / (1.0 + np.exp(-calib_logits))

df['calib_prob'] = calib_preds
df['target'] = y_true

low, high = 0.1600, 0.6260

inconc = df[(df['calib_prob'] >= low) & (df['calib_prob'] <= high)]
decis = df[(df['calib_prob'] < low) | (df['calib_prob'] > high)]

y_true_decis = decis['target']
y_pred_decis = (decis['calib_prob'] > high).astype(int)

tp = int(((y_true_decis == 1) & (y_pred_decis == 1)).sum())
tn = int(((y_true_decis == 0) & (y_pred_decis == 0)).sum())
fp = int(((y_true_decis == 0) & (y_pred_decis == 1)).sum())
fn = int(((y_true_decis == 1) & (y_pred_decis == 0)).sum())
acc = (tp + tn) / len(decis) if len(decis) else 0
sens = tp / (tp + fn) if (tp + fn) else 0
spec = tn / (tn + fp) if (tn + fp) else 0

inconc_cat = int((inconc['target'] == 1).sum())
inconc_norm = int((inconc['target'] == 0).sum())

out = {
    "test_samples_total": len(df),
    "low_threshold": low,
    "high_threshold": high,
    "inconclusive_count": len(inconc),
    "inconclusive_fraction": round(len(inconc) / len(df), 4),
    "inconclusive_per_class": {
        "cataract": inconc_cat,
        "normal": inconc_norm
    },
    "decisive_samples_count": len(decis),
    "accuracy_outside_band": round(acc, 4),
    "sensitivity_outside_band": round(sens, 4),
    "specificity_outside_band": round(spec, 4),
    "confusion_matrix_outside_band": {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn
    }
}
print(json.dumps(out, indent=2))

with open("reports/test_frozen_band_eval.json", "w") as f:
    json.dump(out, f, indent=2)
