import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

print("=" * 80)
print("🧘 PROPER MODEL EVALUATION (Using Actual Labels)")
print("=" * 80)

# Load the model
print("\n📂 Loading trained model...")
model_path = 'Results/yoga_correction_model_stratified.pkl'

with open(model_path, 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
angle_columns = model_data['angle_columns']
pose_means = model_data['pose_means']

print(f"✅ Model loaded")
print(f"   Test MAE: ±{model_data['test_mae']:.2f}°")
print(f"   Test R²: {model_data['test_r2']:.4f}")

# Load the balanced dataset
print("\n📂 Loading training data...")
df = pd.read_csv('Results/Training_Dataset_Balanced.csv')

# Prepare features
X = df[angle_columns].values

# Calculate error targets
good_poses = df[df['Error_Type'] == 'good']
targets = []
for idx, row in df.iterrows():
    pose = row['Pose']
    ideal_angles = pose_means[pose]
    errors = []
    
    for angle_col in angle_columns:
        actual = row[angle_col]
        ideal = ideal_angles[angle_col]
        diff = actual - ideal
        while diff > 180:
            diff -= 360
        while diff < -180:
            diff += 360
        errors.append(diff)
    
    targets.append(errors)

targets = np.array(targets)

# Create stratified split (SAME as training)
y_stratify = (df['Error_Type'] != 'good').astype(int)

X_train, X_test, y_train, y_test, y_train_labels, y_test_labels = train_test_split(
    X, targets, y_stratify,
    test_size=0.2,
    random_state=42,
    stratify=y_stratify
)

# Get predictions on test set
y_test_pred = model.predict(X_test)

# Create binary classification labels: good (0) vs bad (1)
y_true_binary = y_test_labels.astype(int)  # This is already 0=good, 1=bad

# Use predictions to classify: if mean error > threshold, classify as bad
mean_errors_pred = np.mean(np.abs(y_test_pred), axis=1)
threshold = 10  # degrees
y_pred_binary = (mean_errors_pred > threshold).astype(int)

print(f"\n✅ Created test set with stratified split:")
print(f"   Test set size: {len(X_test)}")
print(f"   Good poses in test: {np.sum(y_test_labels == 0)}")
print(f"   Bad poses in test: {np.sum(y_test_labels == 1)}")

# ===== CLASSIFICATION METRICS =====
print("\n" + "=" * 80)
print(f"🎯 CLASSIFICATION METRICS (Threshold: ±{threshold}°)")
print("=" * 80)

precision = precision_score(y_true_binary, y_pred_binary, zero_division=0)
recall = recall_score(y_true_binary, y_pred_binary, zero_division=0)
f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)

print("\n" + "=" * 80)
print("📊 CLASSIFICATION REPORT")
print("=" * 80)

target_names = ['Good Pose', 'Bad Pose']
print("\n" + classification_report(y_true_binary, y_pred_binary, 
                                   labels=[0, 1],
                                   target_names=target_names,
                                   zero_division=0))

# Confusion Matrix
print("\n" + "=" * 80)
print("🔍 CONFUSION MATRIX")
print("=" * 80)

cm = confusion_matrix(y_true_binary, y_pred_binary, labels=[0, 1])
print("\n                Predicted")
print("                Good   Bad")
print(f"Actual Good    [{cm[0,0]:3d}]  [{cm[0,1]:3d}]")
print(f"Actual Bad     [{cm[1,0]:3d}]  [{cm[1,1]:3d}]")

tn, fp, fn, tp = cm.ravel()

print(f"\n   True Negatives (TN):  {tn}  ✓ Correctly identified as good")
print(f"   False Positives (FP): {fp}  ✗ Incorrectly marked as bad")
print(f"   False Negatives (FN): {fn}  ✗ Incorrectly marked as good")
print(f"   True Positives (TP):  {tp}  ✓ Correctly identified as bad")

accuracy = (tn + tp) / (tn + fp + fn + tp)
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0

print(f"\n   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"   Sensitivity (Recall): {sensitivity:.4f} ({sensitivity*100:.2f}%)")
print(f"   Specificity: {specificity:.4f} ({specificity*100:.2f}%)")

# ===== SUMMARY =====
print("\n" + "=" * 80)
print("✨ FINAL EVALUATION SUMMARY")
print("=" * 80)

print(f"\n📊 REGRESSION PERFORMANCE:")
print(f"   Test MAE: ±{model_data['test_mae']:.2f}°")
print(f"   Test R²: {model_data['test_r2']:.4f}")

print(f"\n🎯 BINARY CLASSIFICATION (Good vs Bad @ ±{threshold}°):")
print(f"   Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"   Recall: {recall:.4f} ({recall*100:.2f}%)")
print(f"   F1-Score: {f1:.4f}")
print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"   Specificity: {specificity:.4f} ({specificity*100:.2f}%)")
print(f"   Sensitivity: {sensitivity:.4f} ({sensitivity*100:.2f}%)")

print(f"\n📈 INTERPRETATION:")
print(f"   ✓ Can predict angle errors within ±{model_data['test_mae']:.2f}° on new poses")
print(f"   ✓ Correctly identifies GOOD poses: {specificity*100:.1f}% (specificity)")
print(f"   ✓ Correctly identifies BAD poses: {sensitivity*100:.1f}% (recall)")
print(f"   ✓ When model says 'good': {(tn/(tn+fn))*100:.1f}% are actually good (PPV)")
print(f"   ✓ When model says 'bad': {(tp/(tp+fp))*100:.1f}% are actually bad (NPV)")

print("\n" + "=" * 80)