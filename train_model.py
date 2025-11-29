import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import pickle
import os

print("=" * 80)
print("🧘 YOGA POSE CORRECTION MODEL - STRATIFIED TRAIN/TEST SPLIT")
print("=" * 80)

# Load the balanced training dataset
print("\n📂 Loading balanced training data...")
df = pd.read_csv('Results/Training_Dataset_Balanced.csv')
print(f"✅ Loaded {len(df)} records")

print(f"\nError types distribution (FULL DATASET):")
for error_type in df['Error_Type'].unique():
    count = len(df[df['Error_Type'] == error_type])
    percentage = (count / len(df)) * 100
    print(f"   - {error_type}: {count} ({percentage:.1f}%)")

# Prepare features and targets
print("\n🔧 Preparing data...")

angle_columns = [col for col in df.columns if col not in ['Pose', 'Image_Name', 'Error_Type', 'Original_Image', 'Errors_JSON']]
print(f"Angle features ({len(angle_columns)}): {angle_columns}")

# Create feature matrix X (the angles)
X = df[angle_columns].values

# Calculate error targets (difference from ideal pose)
print("\nCalculating error targets...")

good_poses = df[df['Error_Type'] == 'good']
pose_means = {}

for pose in df['Pose'].unique():
    pose_data = good_poses[good_poses['Pose'] == pose]
    if len(pose_data) > 0:
        pose_means[pose] = pose_data[angle_columns].mean().to_dict()
    else:
        pose_means[pose] = good_poses[angle_columns].mean().to_dict()

# Calculate errors for all rows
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
print(f"✅ Created error targets of shape {targets.shape}")

# ===== STRATIFIED TRAIN/TEST SPLIT =====
print("\n" + "=" * 80)
print("📊 STRATIFIED TRAIN/TEST SPLIT (ENSURES BALANCED CLASSES IN BOTH)")
print("=" * 80)

# Create binary labels for stratification: good (0) vs bad (1)
y_stratify = (df['Error_Type'] != 'good').astype(int)

X_train, X_test, y_train, y_test, stratify_train, stratify_test = train_test_split(
    X, targets, y_stratify,
    test_size=0.2,
    random_state=42,
    stratify=y_stratify  # This ensures balanced split!
)

print(f"\n✅ Data split completed:")
print(f"   Total samples: {len(X)}")
print(f"   Training set: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
print(f"   Test set: {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")

print(f"\n   Class distribution in TRAINING set:")
train_good = np.sum(stratify_train == 0)
train_bad = np.sum(stratify_train == 1)
print(f"      Good poses: {train_good} ({train_good/len(X_train)*100:.1f}%)")
print(f"      Bad poses: {train_bad} ({train_bad/len(X_train)*100:.1f}%)")

print(f"\n   Class distribution in TEST set:")
test_good = np.sum(stratify_test == 0)
test_bad = np.sum(stratify_test == 1)
print(f"      Good poses: {test_good} ({test_good/len(X_test)*100:.1f}%)")
print(f"      Bad poses: {test_bad} ({test_bad/len(X_test)*100:.1f}%)")

# ===== TRAIN THE MODEL =====
print("\n" + "=" * 80)
print("🤖 TRAINING RANDOM FOREST REGRESSION MODEL")
print("=" * 80)

model = RandomForestRegressor(
    n_estimators=150,
    max_depth=25,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\nTraining on {0} samples with {1} features...".format(X_train.shape[0], X_train.shape[1]))
model.fit(X_train, y_train)
print("✅ Model training complete!")

# ===== EVALUATE ON TRAINING SET =====
print("\n" + "=" * 80)
print("📈 TRAINING SET PERFORMANCE")
print("=" * 80)

y_train_pred = model.predict(X_train)

print("\nPer-angle performance on TRAINING set (MAE):")
train_mae_scores = []
for i, angle_col in enumerate(angle_columns):
    mae = mean_absolute_error(y_train[:, i], y_train_pred[:, i])
    train_mae_scores.append(mae)

avg_train_mae = np.mean(train_mae_scores)
train_r2_scores = [r2_score(y_train[:, i], y_train_pred[:, i]) for i in range(len(angle_columns))]
avg_train_r2 = np.mean(train_r2_scores)

print(f"  AVERAGE MAE (TRAINING): {avg_train_mae:.2f}°")
print(f"  AVERAGE R² (TRAINING): {avg_train_r2:.4f}")

# ===== EVALUATE ON TEST SET =====
print("\n" + "=" * 80)
print("📊 TEST SET PERFORMANCE (GENERALIZATION)")
print("=" * 80)

y_test_pred = model.predict(X_test)

print("\nPer-angle performance on TEST set (MAE):")
test_mae_scores = []
for i, angle_col in enumerate(angle_columns):
    mae = mean_absolute_error(y_test[:, i], y_test_pred[:, i])
    test_mae_scores.append(mae)

avg_test_mae = np.mean(test_mae_scores)
test_r2_scores = [r2_score(y_test[:, i], y_test_pred[:, i]) for i in range(len(angle_columns))]
avg_test_r2 = np.mean(test_r2_scores)

print(f"  AVERAGE MAE (TEST): {avg_test_mae:.2f}°")
print(f"  AVERAGE R² (TEST): {avg_test_r2:.4f}")

# ===== BINARY CLASSIFICATION METRICS =====
print("\n" + "=" * 80)
print("🎯 BINARY CLASSIFICATION METRICS (Good vs Bad Pose)")
print("=" * 80)

# Define error threshold for classification
error_threshold = 10  # Poses with mean error > 10° are "bad"

mean_errors_test = np.mean(np.abs(y_test), axis=1)
mean_errors_pred = np.mean(np.abs(y_test_pred), axis=1)

y_true_binary = (mean_errors_test > error_threshold).astype(int)
y_pred_binary = (mean_errors_pred > error_threshold).astype(int)

print(f"\n✅ Using error threshold: ±{error_threshold}°")
print(f"   (Poses with mean error > {error_threshold}° are classified as 'bad')")

# Classification metrics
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

# ===== SAVE THE MODEL =====
model_path = 'Results/yoga_correction_model_stratified.pkl'
print(f"\n💾 Saving model to {model_path}...")
os.makedirs('Results', exist_ok=True)

model_data = {
    'model': model,
    'angle_columns': angle_columns,
    'pose_means': pose_means,
    'train_mae': avg_train_mae,
    'test_mae': avg_test_mae,
    'train_r2': avg_train_r2,
    'test_r2': avg_test_r2
}

with open(model_path, 'wb') as f:
    pickle.dump(model_data, f)

print(f"✅ Model saved!")

# ===== SUMMARY =====
print("\n" + "=" * 80)
print("✨ FINAL MODEL SUMMARY")
print("=" * 80)

print(f"\n📊 REGRESSION PERFORMANCE:")
print(f"   Training MAE: ±{avg_train_mae:.2f}°")
print(f"   Test MAE: ±{avg_test_mae:.2f}°")
print(f"   Training R²: {avg_train_r2:.4f}")
print(f"   Test R²: {avg_test_r2:.4f}")

print(f"\n🎯 BINARY CLASSIFICATION (Good vs Bad):")
print(f"   Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"   Recall: {recall:.4f} ({recall*100:.2f}%)")
print(f"   F1-Score: {f1:.4f}")
print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

print(f"\n📈 WHAT THIS MEANS:")
print(f"   ✓ Model predicts angle errors within ±{avg_test_mae:.2f}° on new poses")
print(f"   ✓ Can distinguish good poses from bad with {precision*100:.1f}% precision")
print(f"   ✓ Catches {recall*100:.1f}% of actual bad poses (sensitivity)")
print(f"   ✓ Correctly classifies {accuracy*100:.1f}% of poses")

print(f"\n💾 Model saved to: {model_path}")
print("=" * 80)