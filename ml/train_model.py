"""
Smart Belt Conveyor Project — ML Training Pipeline
====================================================
Trains models to:
  (A) CLASSIFY belt health status -> Normal / Warning / Critical
  (B) REGRESS days_to_failure -> a continuous countdown estimate

Two algorithms are trained and compared for each task:
  - Random Forest   (robust baseline, very interpretable)
  - XGBoost         (usually higher accuracy, industry-standard for tabular sensor data)

IMPORTANT ML PRACTICE USED HERE:
We split train/test BY CYCLE ID, not by random rows. If we split randomly,
readings from the same belt life-cycle could appear in both train and test
sets, letting the model "cheat" by memorizing a cycle it partially saw.
Splitting by whole cycles simulates the real situation: predicting failure
on a belt cycle the model has NEVER seen before.

Outputs:
  - conveyor_model_classifier.joblib   (best classification model)
  - conveyor_model_regressor.joblib    (best regression model)
  - scaler.joblib                      (feature scaler, needed for inference)
  - feature_importance.png
  - confusion_matrix.png
  - model_comparison.png
"""

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_absolute_error, r2_score
)
from xgboost import XGBClassifier, XGBRegressor

RAW_FEATURES = [
    "vibration_mm_s", "temperature_C", "belt_speed_m_s",
    "load_kg", "misalignment_deg", "tension_pct", "acoustic_dB"
]

# ------------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------------
print("Loading dataset...")
df = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "data", "conveyor_sensor_data.csv"), parse_dates=["timestamp"])
df = df.sort_values(["cycle_id", "time_in_cycle_s"]).reset_index(drop=True)

# ------------------------------------------------------------------
# 2. FEATURE ENGINEERING
#    Raw snapshot values aren't enough for TRUE prediction -- a model
#    needs to see TRENDS (is vibration rising? how fast?) which is
#    exactly what a human inspector would intuitively look for.
#    We add rolling mean + rate-of-change per sensor, per cycle.
# ------------------------------------------------------------------
print("Engineering trend features (rolling mean + rate of change)...")
WINDOW = 6  # ~1 hour of readings at 10-min intervals

for col in RAW_FEATURES:
    df[f"{col}_roll_mean"] = (
        df.groupby("cycle_id")[col]
          .transform(lambda s: s.rolling(WINDOW, min_periods=1).mean())
    )
    df[f"{col}_rate"] = (
        df.groupby("cycle_id")[col]
          .transform(lambda s: s.diff().rolling(WINDOW, min_periods=1).mean())
          .fillna(0)
    )

FEATURE_COLS = RAW_FEATURES + [f"{c}_roll_mean" for c in RAW_FEATURES] + [f"{c}_rate" for c in RAW_FEATURES]

# ------------------------------------------------------------------
# 3. TRAIN / TEST SPLIT BY CYCLE (prevents data leakage)
# ------------------------------------------------------------------
all_cycles = df["cycle_id"].unique()
rng = np.random.default_rng(42)
rng.shuffle(all_cycles)

split_idx = int(len(all_cycles) * 0.75)
train_cycles, test_cycles = all_cycles[:split_idx], all_cycles[split_idx:]

train_df = df[df["cycle_id"].isin(train_cycles)]
test_df = df[df["cycle_id"].isin(test_cycles)]

print(f"Train: {len(train_df)} rows from {len(train_cycles)} cycles")
print(f"Test:  {len(test_df)} rows from {len(test_cycles)} cycles")

X_train, X_test = train_df[FEATURE_COLS], test_df[FEATURE_COLS]

# Scale features (helps some models, harmless for tree models, needed if you later add NN/SVM)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------------------------------------------
# 4. TASK A: CLASSIFICATION (Normal / Warning / Critical)
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("TASK A: Health Status Classification")
print("=" * 60)

le = LabelEncoder()
y_train_cls = le.fit_transform(train_df["health_status"])
y_test_cls = le.transform(test_df["health_status"])

rf_clf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, class_weight="balanced")
rf_clf.fit(X_train, y_train_cls)
rf_pred = rf_clf.predict(X_test)
rf_acc = accuracy_score(y_test_cls, rf_pred)

xgb_clf = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, eval_metric="mlogloss")
xgb_clf.fit(X_train, y_train_cls)
xgb_pred = xgb_clf.predict(X_test)
xgb_acc = accuracy_score(y_test_cls, xgb_pred)

print(f"\nRandom Forest Accuracy: {rf_acc:.4f}")
print(f"XGBoost Accuracy:       {xgb_acc:.4f}")

best_clf_name = "XGBoost" if xgb_acc >= rf_acc else "Random Forest"
best_clf = xgb_clf if xgb_acc >= rf_acc else rf_clf
best_pred = xgb_pred if xgb_acc >= rf_acc else rf_pred
print(f"\n>>> Best classifier: {best_clf_name}")

print("\nClassification Report (best model):")
print(classification_report(y_test_cls, best_pred, target_names=le.classes_))

# Confusion matrix plot
cm = confusion_matrix(y_test_cls, best_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_)
plt.title(f"Confusion Matrix — {best_clf_name} (Test Cycles Only)")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
plt.close()

# ------------------------------------------------------------------
# 5. TASK B: REGRESSION (days_to_failure)
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("TASK B: Days-to-Failure Regression")
print("=" * 60)

y_train_reg = train_df["days_to_failure"]
y_test_reg = test_df["days_to_failure"]

rf_reg = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42)
rf_reg.fit(X_train, y_train_reg)
rf_reg_pred = rf_reg.predict(X_test)
rf_mae = mean_absolute_error(y_test_reg, rf_reg_pred)
rf_r2 = r2_score(y_test_reg, rf_reg_pred)

xgb_reg = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42)
xgb_reg.fit(X_train, y_train_reg)
xgb_reg_pred = xgb_reg.predict(X_test)
xgb_mae = mean_absolute_error(y_test_reg, xgb_reg_pred)
xgb_r2 = r2_score(y_test_reg, xgb_reg_pred)

print(f"\nRandom Forest -> MAE: {rf_mae:.3f} days | R²: {rf_r2:.4f}")
print(f"XGBoost       -> MAE: {xgb_mae:.3f} days | R²: {xgb_r2:.4f}")

best_reg_name = "XGBoost" if xgb_mae <= rf_mae else "Random Forest"
best_reg = xgb_reg if xgb_mae <= rf_mae else rf_reg
print(f"\n>>> Best regressor: {best_reg_name}")

# ------------------------------------------------------------------
# 6. FEATURE IMPORTANCE (which sensors matter most -> tells your team
#    which physical sensors are worth prioritizing on the real hardware)
# ------------------------------------------------------------------
importances = best_clf.feature_importances_
imp_df = pd.DataFrame({"feature": FEATURE_COLS, "importance": importances}).sort_values("importance", ascending=False).head(12)

plt.figure(figsize=(8, 6))
sns.barplot(data=imp_df, y="feature", x="importance", palette="viridis")
plt.title(f"Top Feature Importances — {best_clf_name} (Health Classification)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)
plt.close()

# ------------------------------------------------------------------
# 7. MODEL COMPARISON CHART
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].bar(["Random Forest", "XGBoost"], [rf_acc, xgb_acc], color=["#4C72B0", "#DD8452"])
axes[0].set_title("Classification Accuracy")
axes[0].set_ylim(0, 1)
for i, v in enumerate([rf_acc, xgb_acc]):
    axes[0].text(i, v + 0.02, f"{v:.3f}", ha="center")

axes[1].bar(["Random Forest", "XGBoost"], [rf_mae, xgb_mae], color=["#4C72B0", "#DD8452"])
axes[1].set_title("Regression MAE (days) — lower is better")
for i, v in enumerate([rf_mae, xgb_mae]):
    axes[1].text(i, v + 0.02, f"{v:.3f}", ha="center")

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=120)
plt.close()

# ------------------------------------------------------------------
# 8. SAVE MODELS FOR DASHBOARD / INFERENCE USE
# ------------------------------------------------------------------
joblib.dump(best_clf, "conveyor_model_classifier.joblib")
joblib.dump(best_reg, "conveyor_model_regressor.joblib")
joblib.dump(scaler, "scaler.joblib")
joblib.dump(le, "label_encoder.joblib")
joblib.dump(FEATURE_COLS, "feature_columns.joblib")

print("\n" + "=" * 60)
print("DONE. Saved models:")
print("  conveyor_model_classifier.joblib")
print("  conveyor_model_regressor.joblib")
print("  scaler.joblib, label_encoder.joblib, feature_columns.joblib")
print("Saved plots: confusion_matrix.png, feature_importance.png, model_comparison.png")
print("=" * 60)
