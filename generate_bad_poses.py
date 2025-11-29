import pandas as pd
import numpy as np
import os

print("=" * 80)
print("🧘 IMPROVED SYNTHETIC BAD POSES GENERATION")
print("=" * 80)
print("Strategy: Larger angle errors + Balanced classes + More variations")
print("=" * 80)

# Read the good poses data
good_poses_df = pd.read_csv('Results/All_Poses_Angles.csv')

print(f"\n📊 Starting with {len(good_poses_df)} good pose records")

# List of angle columns (exclude Pose and Image_Name)
angle_columns = [col for col in good_poses_df.columns if col not in ['Pose', 'Image_Name']]
print(f"Angle columns to modify: {len(angle_columns)}")

# Create a new dataframe to store bad poses
bad_poses_list = []

# For each good pose, generate 6 bad variations with LARGER errors
print("\n🔧 Generating bad pose variations...")

for idx, row in good_poses_df.iterrows():
    if idx % 50 == 0:
        print(f"   Processing good pose {idx}/{len(good_poses_df)}...")
    
    pose_name = row['Pose']
    image_name = row['Image_Name']
    
    # ===== MEDIUM ERRORS (±15-25°) =====
    # Generate 3 medium error versions per good pose
    for med_var in range(3):
        bad_row = row.copy()
        errors = {}
        
        # Randomly select 2-4 angles to modify
        num_angles_to_modify = np.random.randint(2, 5)
        angles_to_modify = np.random.choice(angle_columns, num_angles_to_modify, replace=False)
        
        for angle_col in angles_to_modify:
            # Medium error: ±15-25 degrees
            error_amount = np.random.uniform(15, 25) * np.random.choice([-1, 1])
            new_angle = row[angle_col] + error_amount
            new_angle = new_angle % 360
            bad_row[angle_col] = new_angle
            errors[angle_col] = error_amount
        
        bad_row['Error_Type'] = 'bad_medium'
        bad_row['Original_Image'] = image_name
        bad_row['Errors_JSON'] = str(errors)
        bad_row['Image_Name'] = f"{pose_name}_bad_med_{idx}_{med_var}.jpg"
        bad_poses_list.append(bad_row)
    
    # ===== LARGE ERRORS (±25-45°) =====
    # Generate 3 large error versions per good pose
    for large_var in range(3):
        bad_row = row.copy()
        errors = {}
        
        # Randomly select 2-4 angles to modify
        num_angles_to_modify = np.random.randint(2, 5)
        angles_to_modify = np.random.choice(angle_columns, num_angles_to_modify, replace=False)
        
        for angle_col in angles_to_modify:
            # Large error: ±25-45 degrees
            error_amount = np.random.uniform(25, 45) * np.random.choice([-1, 1])
            new_angle = row[angle_col] + error_amount
            new_angle = new_angle % 360
            bad_row[angle_col] = new_angle
            errors[angle_col] = error_amount
        
        bad_row['Error_Type'] = 'bad_large'
        bad_row['Original_Image'] = image_name
        bad_row['Errors_JSON'] = str(errors)
        bad_row['Image_Name'] = f"{pose_name}_bad_large_{idx}_{large_var}.jpg"
        bad_poses_list.append(bad_row)

# Create dataframe with bad poses
bad_poses_df = pd.DataFrame(bad_poses_list)

print(f"\n✅ Generated {len(bad_poses_df)} synthetic bad poses:")
print(f"   - Medium errors (±15-25°): {len(bad_poses_df[bad_poses_df['Error_Type'] == 'bad_medium'])}")
print(f"   - Large errors (±25-45°): {len(bad_poses_df[bad_poses_df['Error_Type'] == 'bad_large'])}")

# Add label to good poses
good_poses_df['Error_Type'] = 'good'
good_poses_df['Original_Image'] = good_poses_df['Image_Name']
good_poses_df['Errors_JSON'] = '{}'

# ===== BALANCE THE DATASET =====
print("\n⚖️  BALANCING DATASET...")
print(f"   Good poses: {len(good_poses_df)}")
print(f"   Bad poses: {len(bad_poses_df)}")
print(f"   Ratio: {len(bad_poses_df) / len(good_poses_df):.2f}:1")

# Option: Keep only equal amounts for perfect balance
# Undersample bad poses to match good poses count
if len(bad_poses_df) > len(good_poses_df):
    bad_poses_df = bad_poses_df.sample(n=len(good_poses_df), random_state=42)
    print(f"\n   Undersampled bad poses to {len(bad_poses_df)} for balance")
    print(f"   New ratio: {len(bad_poses_df) / len(good_poses_df):.2f}:1 (1:1 BALANCED)")

# Combine good and bad poses
combined_df = pd.concat([good_poses_df, bad_poses_df], ignore_index=True)

# Shuffle the data
combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\n📊 FINAL COMBINED DATASET:")
print(f"   Total records: {len(combined_df)}")
print(f"   Good poses: {len(combined_df[combined_df['Error_Type'] == 'good'])}")
print(f"   Bad poses: {len(combined_df[combined_df['Error_Type'] != 'good'])}")
print(f"   Class distribution:")
for error_type in combined_df['Error_Type'].unique():
    count = len(combined_df[combined_df['Error_Type'] == error_type])
    percentage = (count / len(combined_df)) * 100
    print(f"     - {error_type}: {count} ({percentage:.1f}%)")

# Save the combined dataset
output_file = 'Results/Training_Dataset_Balanced.csv'
combined_df.to_csv(output_file, index=False)

print(f"\n✅ Saved balanced dataset to: {output_file}")

print("\n" + "=" * 80)
print("📈 KEY IMPROVEMENTS:")
print("=" * 80)
print("✓ Larger angle errors (±15-45°) → Better separation for learning")
print("✓ Balanced classes (1:1 ratio) → No majority class bias")
print("✓ More variations (6 per pose) → Better generalization")
print("✓ Mix of medium & large errors → Learning different error levels")
print("\n🚀 Next step: Run train_model.py with this new dataset!")
print("=" * 80)