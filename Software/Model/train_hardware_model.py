"""
MaaSure Hardware-Optimized Model Training
Trains model using only MAX30102 sensor features: heart_rate, spo2, hrv
"""

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.multioutput import MultiOutputClassifier
import pandas as pd
import joblib

print("=" * 70)
print("  MaaSure Hardware-Optimized Model Training")
print("  Using only: Heart Rate, SpO2, HRV")
print("=" * 70)

# Load original dataset
print("\n[1/7] Loading dataset...")
df = pd.read_csv('Data/combined_maasure.csv')
print(f"✓ Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")

# Define target variables
targets = ['anemia_risk', 'preeclampsia_risk', 'infection_risk', 'gdm_risk', 'thyroid_risk']

# HARDWARE-AVAILABLE FEATURES ONLY
hardware_features = ['heart_rate', 'spo2', 'hrv']

# Check if features exist in dataset
print(f"\n[2/7] Checking available features...")
available_features = [f for f in hardware_features if f in df.columns]
missing_features = set(hardware_features) - set(available_features)

print(f"✓ Available hardware features: {available_features}")
if missing_features:
    print(f"⚠ Missing features: {missing_features}")
    print("  Note: These will need to be derived or the dataset updated")

# Prepare data with only hardware-available features
print(f"\n[3/7] Preparing training data...")
X = df[available_features]
Y = df[targets]

print(f"✓ Feature matrix: {X.shape}")
print(f"✓ Target matrix: {Y.shape}")
print(f"\nFeature statistics:")
print(X.describe())

# Split data
print(f"\n[4/7] Splitting data (80% train, 20% test)...")
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
print(f"✓ Training samples: {X_train.shape[0]}")
print(f"✓ Testing samples: {X_test.shape[0]}")

# Train hardware-optimized model
print(f"\n[5/7] Training XGBoost MultiOutput model...")
print("  This may take a few minutes...")
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
multi_target_xgb = MultiOutputClassifier(xgb, n_jobs=-1)

multi_target_xgb.fit(X_train, Y_train)
print("✓ Training complete!")

# Evaluate model
print(f"\n[6/7] Evaluating model performance...")
Y_pred = multi_target_xgb.predict(X_test)

print("\n" + "=" * 70)
print("  MODEL PERFORMANCE REPORT")
print("=" * 70)

for i, target in enumerate(targets):
    accuracy = accuracy_score(Y_test.iloc[:, i], Y_pred[:, i])
    print(f"\n{target.upper().replace('_', ' ')}:")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(classification_report(Y_test.iloc[:, i], Y_pred[:, i], zero_division=0))

# Save hardware-optimized model
print(f"\n[7/7] Saving model...")
joblib.dump(multi_target_xgb, 'maasure_hardware_model.joblib')
joblib.dump(available_features, 'hardware_features.pkl')

print("\n" + "=" * 70)
print("  ✓ SUCCESS - Model Training Complete!")
print("=" * 70)
print(f"  Model saved: maasure_hardware_model.joblib")
print(f"  Features: {available_features}")
print(f"\n  Next step: Run inference bridge")
print(f"    cd ../src")
print(f"    python inference_bridge_simple.py")
print("=" * 70)

# Test inference with sample data
print(f"\n[BONUS] Testing inference with sample data...")
sample_data = pd.DataFrame({
    'heart_rate': [75.0],
    'spo2': [98.0],
    'hrv': [45.0]
})

predictions = multi_target_xgb.predict(sample_data)
probabilities = multi_target_xgb.predict_proba(sample_data)

print(f"\nSample Input: HR=75 bpm, SpO2=98%, HRV=45 ms")
print("\nRisk Predictions:")
for i, target in enumerate(targets):
    risk = predictions[0][i]
    prob = probabilities[i][0][1] * 100 if len(probabilities[i][0]) > 1 else 0
    status = "⚠ HIGH RISK" if risk == 1 else "✓ Low Risk"
    print(f"  {target.replace('_', ' ').title():20s}: {status:12s} ({prob:5.1f}%)")

print("\n✓ Model is ready for deployment!")
