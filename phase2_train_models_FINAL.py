import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import joblib

print("="*70)
print("STEP 3: TRAINING ML MODELS (FINAL)")
print("="*70)

# Load augmented training data
try:
    df = pd.read_csv('mmod_training_data.csv')
except FileNotFoundError:
    print("ERROR: mmod_training_data.csv not found. Please run phase1_data_augmentation.py first.")
    exit(1)

# ============================================================
# CREATE LABELS FOR HEALING PREDICTOR
# ============================================================
# Use the healing_success column already calculated in phase1
# (healing_efficiency > 80% = SUCCESS, otherwise = FAILURE)

print("\n📊 Healing Success Distribution:")
print(df['healing_success'].value_counts())

# Features for ML
# For Arduino sensor data only (no NASA ORDEM fields)
print("Columns in dataset:")
print(df.columns)
feature_cols = [
    'strain_delta',
    'recovery_rate',
    'healing_efficiency',
    'residual_strain',
    'force_impact',
    'pressure_spike',
    'temp_delta',
    'force_delta'
]

X = df[feature_cols].fillna(0)
X['pressure_spike'] = X['pressure_spike'].astype(int)

# Labels
y_severity = df['severity_class']
y_healing_success = df['healing_success']

# Encode labels
le_severity = LabelEncoder()
y_severity_encoded = le_severity.fit_transform(y_severity)

le_healing = LabelEncoder()
y_healing_encoded = le_healing.fit_transform(y_healing_success)

print(f"\n Dataset: {len(df)} samples")
print(f" Features: {len(feature_cols)}")
print(f" Severity Classes: {list(le_severity.classes_)}")
print(f" Healing Success Classes: {list(le_healing.classes_)}")

# Split data
X_train, X_test, y_sev_train, y_sev_test = train_test_split(
    X, y_severity_encoded, test_size=0.2, random_state=42, stratify=y_severity_encoded
)

_, _, y_heal_train, y_heal_test = train_test_split(
    X, y_healing_encoded, test_size=0.2, random_state=42, stratify=y_healing_encoded
)

print(f"\n🔧 Training set: {len(X_train)} samples")
print(f"🔧 Test set: {len(X_test)} samples")

# ============================================================
# MODEL 1: Random Forest Severity Classifier (GREEN/YELLOW/RED)
# ============================================================
print("\n" + "="*70)
print("[1/3] Training Random Forest Severity Classifier...")
print("      (Predicts: GREEN, YELLOW, or RED severity)")
print("="*70)

rf_severity = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

rf_severity.fit(X_train, y_sev_train)
rf_sev_accuracy = rf_severity.score(X_test, y_sev_test)

print(f" Accuracy: {rf_sev_accuracy:.2%}")
print("\n Classification Report:")
y_pred_sev = rf_severity.predict(X_test)
print(classification_report(y_sev_test, y_pred_sev, target_names=le_severity.classes_))

# ============================================================
# MODEL 2: Random Forest Healing Success Predictor (SUCCESS/FAILURE)
# ============================================================
print("\n" + "="*70)
print("[2/3] Training Random Forest Healing Success Predictor...")
print("      (Predicts: SUCCESS or FAILURE)")
print("      * Predicts probability of successful healing (>80% recovery) *")
print("="*70)

rf_healing = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=2,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

rf_healing.fit(X_train, y_heal_train)
rf_heal_accuracy = rf_healing.score(X_test, y_heal_test)

print(f" Accuracy: {rf_heal_accuracy:.2%}")
print("\n Classification Report:")
y_pred_heal = rf_healing.predict(X_test)
print(classification_report(
    y_heal_test,
    y_pred_heal,
    labels=[0, 1],
    target_names=["FAILURE", "SUCCESS"]
))

print("\n Confusion Matrix:")
print(confusion_matrix(y_heal_test, y_pred_heal))

print(f"\n Feature Importance (top 5):")
importances_heal = sorted(zip(feature_cols, rf_healing.feature_importances_), 
                          key=lambda x: x[1], reverse=True)
for feat, imp in importances_heal[:5]:
    print(f"   {feat:20s}: {imp:.3f}")

# ============================================================
# MODEL 3: Isolation Forest Anomaly Detector
# ============================================================
print("\n" + "="*70)
print("[3/3] Training Isolation Forest Anomaly Detector...")
print("      (Detects unusual impact patterns)")
print("="*70)

iso_model = IsolationForest(
    contamination=0.1,
    random_state=42,
    n_jobs=-1
)

iso_model.fit(X_train)
print(" Model trained")

# Test on Test 4 (the one with non-monotonic recovery pattern)
print("\n Testing anomaly detection on Test 4...")
test_4_data = df[df['test_id'] == 4][feature_cols]
if len(test_4_data) > 0:
    test_4_copy = test_4_data.copy()
    test_4_copy['pressure_spike'] = test_4_copy['pressure_spike'].astype(int)
    anomaly_score = iso_model.score_samples(test_4_copy.iloc[[0]])
    is_anomaly = iso_model.predict(test_4_copy.iloc[[0]])
    print(f"   Anomaly Score: {anomaly_score[0]:.3f}")
    print(f"   Flagged: {'YES  ANOMALY DETECTED' if is_anomaly[0] == -1 else 'NO (normal pattern)'}")

# ============================================================
# SAVE MODELS
# ============================================================
print("\n" + "="*70)
print("SAVING MODELS...")
print("="*70)

joblib.dump(rf_severity, 'severity_classifier.joblib')
print(" severity_classifier.joblib (GREEN/YELLOW/RED predictor)")

joblib.dump(rf_healing, 'healing_predictor.joblib')
print(" healing_predictor.joblib (SUCCESS/FAILURE predictor)")

joblib.dump(iso_model, 'anomaly_detector.joblib')
print(" anomaly_detector.joblib (unusual pattern detector)")

joblib.dump(le_severity, 'label_encoder_severity.joblib')
print(" label_encoder_severity.joblib")

joblib.dump(le_healing, 'label_encoder_healing.joblib')
print(" label_encoder_healing.joblib")

print("\n" + "="*70)
print(" FINAL MODELS TRAINED SUCCESSFULLY!")
print("="*70)
print("\nYour 3-Model System:")
print("  1. Severity Classifier (GREEN/YELLOW/RED)")
print(f"     → Accuracy: {rf_sev_accuracy:.1%}")
print("  2. Healing Success Predictor (SUCCESS/FAILURE)")
print(f"     → Accuracy: {rf_heal_accuracy:.1%}")
print("  3. Anomaly Detector (flags unusual patterns)")
print("     → Identifies non-standard recovery behavior")
