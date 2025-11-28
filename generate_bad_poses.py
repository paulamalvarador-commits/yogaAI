import pandas as pd
import numpy as np
import os

# Read the good poses data
good_poses_df = pd.read_csv('Results/All_Poses_Angles.csv')

print("=" * 80)
print("🧘 GENERATING SYNTHETIC BAD POSES FOR TRAINING")
print("=" * 80)
print(f"Starting with {len(good_poses_df)} good pose records")

# List of angle columns (exclude Pose and Image_Name)
angle_columns = [col for col in good_poses_df.columns if col not in ['Pose', 'Image_Name']]
print(f"Angle columns: {angle_columns}")

# Create a new dataframe to store bad poses
bad_poses_list = []

# For each good pose, generate bad variations
for idx, row in good_poses_df.iterrows():
    pose_name = row['Pose']
    image_name = row['Image_Name']
    
    # ===== SUBTLE ERRORS (±5-15°) =====
    # Generate 2 subtle error versions per good pose
    for subtle_var in range(2):
        bad_row = row.copy()
        errors = {}
        
        # Randomly select 2-4 angles to modify slightly
        num_angles_to_modify = np.random.randint(2, 5)
        angles_to_modify = np.random.choice(angle_columns, num_angles_to_modify, replace=False)
        
        for angle_col in angles_to_modify:
            # Subtle error: ±5-15 degrees
            error_amount = np.random.uniform(5, 15) * np.random.choice([-1, 1])
            new_angle = row[angle_col] + error_amount
            # Keep angles in valid range (0-360)
            new_angle = new_angle % 360
            bad_row[angle_col] = new_angle
            errors[angle_col] = error_amount
        
        bad_row['Error_Type'] = 'subtle'
        bad_row['Original_Image'] = image_name
        bad_row['Errors_JSON'] = str(errors)
        bad_row['Image_Name'] = f"{pose_name}_bad_subtle_{idx}_{subtle_var}.jpg"
        bad_poses_list.append(bad_row)
    
    # ===== OBVIOUS ERRORS (±15-30°) =====
    # Generate 2 obvious error versions per good pose
    for obvious_var in range(2):
        bad_row = row.copy()
        errors = {}
        
        # Randomly select 2-4 angles to modify obviously
        num_angles_to_modify = np.random.randint(2, 5)
        angles_to_modify = np.random.choice(angle_columns, num_angles_to_modify, replace=False)
        
        for angle_col in angles_to_modify:
            # Obvious error: ±15-30 degrees
            error_amount = np.random.uniform(15, 30) * np.random.choice([-1, 1])
            new_angle = row[angle_col] + error_amount
            # Keep angles in valid range (0-360)
            new_angle = new_angle % 360
            bad_row[angle_col] = new_angle
            errors[angle_col] = error_amount
        
        bad_row['Error_Type'] = 'obvious'
        bad_row['Original_Image'] = image_name
        bad_row['Errors_JSON'] = str(errors)
        bad_row['Image_Name'] = f"{pose_name}_bad_obvious_{idx}_{obvious_var}.jpg"
        bad_poses_list.append(bad_row)

# Create dataframe with bad poses
bad_poses_df = pd.DataFrame(bad_poses_list)

print(f"\n✅ Generated {len(bad_poses_df)} synthetic bad poses:")
print(f"   - Subtle errors: {len(bad_poses_df[bad_poses_df['Error_Type'] == 'subtle'])}")
print(f"   - Obvious errors: {len(bad_poses_df[bad_poses_df['Error_Type'] == 'obvious'])}")

# Add label column to good poses
good_poses_df['Error_Type'] = 'good'
good_poses_df['Original_Image'] = good_poses_df['Image_Name']
good_poses_df['Errors_JSON'] = '{}'  # No errors for good poses

# Combine good and bad poses
combined_df = pd.concat([good_poses_df, bad_poses_df], ignore_index=True)

# Shuffle the data
combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\n📊 COMBINED DATASET:")
print(f"   Total records: {len(combined_df)}")
print(f"   Good poses: {len(combined_df[combined_df['Error_Type'] == 'good'])}")
print(f"   Bad poses: {len(combined_df[combined_df['Error_Type'] != 'good'])}")
print(f"   Ratio: {len(combined_df[combined_df['Error_Type'] != 'good']) / len(combined_df) * 100:.1f}% bad, {len(combined_df[combined_df['Error_Type'] == 'good']) / len(combined_df) * 100:.1f}% good")

# Save the combined dataset
output_file = 'Results/Training_Dataset_With_Errors.csv'
combined_df.to_csv(output_file, index=False)

print(f"\n✅ Saved combined dataset to: {output_file}")
print("\n📋 Column names in the dataset:")
print(combined_df.columns.tolist())

print(f"\n📈 Sample data:")
print(combined_df[['Pose', 'Image_Name', 'Error_Type', 'Errors_JSON']].head(10))

print("\n" + "=" * 80)
print("✨ Next step: Use this dataset to train a correction model!")
print("=" * 80)