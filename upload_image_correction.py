import cv2
import mediapipe as mp
import numpy as np
import pickle
import math
import os
import sys

print("=" * 80)
print("🧘 YOGA POSE CORRECTION SYSTEM - IMAGE UPLOAD")
print("=" * 80)

# Load the trained model
print("\n📂 Loading trained model...")
model_path = 'Results/yoga_correction_model.pkl'

if not os.path.exists(model_path):
    print(f"❌ ERROR: Model not found at {model_path}")
    print("Please run train_model.py first!")
    exit(1)

with open(model_path, 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
angle_columns = model_data['angle_columns']
pose_means = model_data['pose_means']
mae = model_data['mae']
r2 = model_data['r2']

print(f"✅ Model loaded! (Accuracy: ±{mae:.2f}°, R²: {r2:.4f})")

# Initialize MediaPipe
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5, model_complexity=2)
mp_drawing = mp.solutions.drawing_utils


def detectPose(image):
    """Detect pose landmarks in an image"""
    output_image = image.copy()
    imageRGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(imageRGB)
    height, width, _ = image.shape
    landmarks = []

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            image=output_image,
            landmark_list=results.pose_landmarks,
            connections=mp_pose.POSE_CONNECTIONS
        )
        for landmark in results.pose_landmarks.landmark:
            landmarks.append((
                int(landmark.x * width),
                int(landmark.y * height),
                landmark.z * width
            ))
    return output_image, landmarks


def calculateAngle(landmark1, landmark2, landmark3):
    """Calculate angle between three landmarks"""
    x1, y1, _ = landmark1
    x2, y2, _ = landmark2
    x3, y3, _ = landmark3

    angle = math.degrees(math.atan2(y3 - y2, x3 - x2) - math.atan2(y1 - y2, x1 - x2))

    if angle < 0:
        angle += 360

    return angle


def angles_finder(landmarks):
    """Calculate all 14 angles from landmarks"""
    left_elbow_angle = calculateAngle(
        landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value],
        landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value],
        landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
    )

    right_elbow_angle = calculateAngle(
        landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
    )

    left_shoulder_angle = calculateAngle(
        landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value],
        landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value],
        landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    )

    right_shoulder_angle = calculateAngle(
        landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value]
    )

    left_knee_angle = calculateAngle(
        landmarks[mp_pose.PoseLandmark.LEFT_HIP.value],
        landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value],
        landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
    )

    right_knee_angle = calculateAngle(
        landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value]
    )

    angle_for_ardhaChandrasana1 = calculateAngle(
        landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value],
        landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
    )

    angle_for_ardhaChandrasana2 = calculateAngle(
        landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value],
        landmarks[mp_pose.PoseLandmark.LEFT_HIP.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value]
    )

    hand_angle = calculateAngle(
        landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value]
    )

    left_hip_angle = calculateAngle(
        landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value],
        landmarks[mp_pose.PoseLandmark.LEFT_HIP.value],
        landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
    )

    right_hip_angle = calculateAngle(
        landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value]
    )

    neck_angle_uk = calculateAngle(
        landmarks[mp_pose.PoseLandmark.NOSE.value],
        landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    )

    left_wrist_angle_bk = calculateAngle(
        landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value],
        landmarks[mp_pose.PoseLandmark.LEFT_HIP.value],
        landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
    )

    right_wrist_angle_bk = calculateAngle(
        landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value]
    )

    return [
        left_elbow_angle, right_elbow_angle, left_shoulder_angle, right_shoulder_angle,
        left_knee_angle, right_knee_angle, angle_for_ardhaChandrasana1, angle_for_ardhaChandrasana2,
        hand_angle, left_hip_angle, right_hip_angle, neck_angle_uk, left_wrist_angle_bk, right_wrist_angle_bk
    ]


def get_correction_feedback(angles, errors):
    """Generate human-readable feedback from angle errors"""
    
    adjustments = {
        'left_elbow_angle': ('left elbow', 'wider', 'narrower'),
        'right_elbow_angle': ('right elbow', 'wider', 'narrower'),
        'left_shoulder_angle': ('left shoulder', 'back', 'forward'),
        'right_shoulder_angle': ('right shoulder', 'back', 'forward'),
        'left_knee_angle': ('left knee', 'straighten', 'bend'),
        'right_knee_angle': ('right knee', 'straighten', 'bend'),
        'angle_for_ardhaChandrasana1': ('hip alignment', 'rotate', 'adjust'),
        'angle_for_ardhaChandrasana2': ('hip alignment', 'rotate', 'adjust'),
        'hand_angle': ('hands', 'apart', 'together'),
        'left_hip_angle': ('left hip', 'open', 'close'),
        'right_hip_angle': ('right hip', 'open', 'close'),
        'neck_angle_uk': ('neck', 'back', 'forward'),
        'left_wrist_angle_bk': ('left wrist', 'rotate', 'adjust'),
        'right_wrist_angle_bk': ('right wrist', 'rotate', 'adjust'),
    }
    
    error_tuples = []
    for i, angle_col in enumerate(angle_columns):
        error = errors[i]
        if abs(error) > 5:
            error_tuples.append((angle_col, error, abs(error)))
    
    error_tuples.sort(key=lambda x: x[2], reverse=True)
    
    feedback = []
    
    if len(error_tuples) == 0:
        feedback.append("✅ EXCELLENT! Your pose looks correct!")
    else:
        feedback.append(f"⚠️  ADJUSTMENTS NEEDED ({len(error_tuples)} corrections):\n")
        
        for rank, (angle_col, error, abs_error) in enumerate(error_tuples, 1):
            body_part, direction_pos, direction_neg = adjustments.get(angle_col, (angle_col, 'move', 'adjust'))
            
            if error > 0:
                direction = direction_pos
            else:
                direction = direction_neg
            
            feedback.append(f"{rank}. {body_part.upper()}: Move {direction} by {abs_error:.1f}°")
    
    return feedback


def analyze_pose(image_path):
    """Analyze a yoga pose from an image file"""
    
    # Check if file exists
    if not os.path.exists(image_path):
        print(f"❌ ERROR: File not found at {image_path}")
        return False
    
    print(f"\n📸 Analyzing pose from: {image_path}")
    
    # Read image
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ ERROR: Could not read image. Make sure it's a valid image file (jpg, png, etc)")
        return False
    
    print(f"✅ Image loaded: {image.shape[1]}x{image.shape[0]} pixels")
    
    # Detect pose
    output_image, landmarks = detectPose(image)
    
    if not landmarks:
        print("❌ No pose detected in image.")
        print("   Make sure:")
        print("   - The person is clearly visible")
        print("   - The entire body is in frame")
        print("   - The lighting is adequate")
        return False
    
    print(f"✅ Pose detected! Found {len(landmarks)} body landmarks")
    
    # Calculate angles
    angles = angles_finder(landmarks)
    angles_array = np.array(angles).reshape(1, -1)
    
    # Predict errors using model
    errors = model.predict(angles_array)[0]
    
    # Generate feedback
    feedback = get_correction_feedback(angles, errors)
    
    # Display results
    print("\n" + "=" * 80)
    print("📊 POSE ANALYSIS RESULTS")
    print("=" * 80)
    for line in feedback:
        print(line)
    
    print("\n📈 Detailed Angle Information:")
    print("-" * 80)
    for i, angle_col in enumerate(angle_columns):
        current_angle = angles[i]
        error = errors[i]
        status = "✓" if abs(error) <= 5 else "✗"
        print(f"{status} {angle_col:30s}: {current_angle:6.1f}° (error: {error:+6.1f}°)")
    
    print("=" * 80)
    
    # Save corrected image with landmarks
    output_path = "pose_analysis_output.jpg"
    cv2.imwrite(output_path, output_image)
    print(f"\n✅ Annotated image saved to: {output_path}")
    
    return True


def main():
    """Main interactive function"""
    print("\n" + "=" * 80)
    print("📋 HOW TO USE:")
    print("=" * 80)
    print("\nProvide the path to your yoga pose image.")
    print("Examples:")
    print("  - /path/to/your/image.jpg")
    print("  - ../Yoga_Poses-Dataset/TRAIN/Triangle/Images/image.jpg")
    print("  - relative/path/to/image.png")
    print("\n" + "=" * 80)
    
    while True:
        print("\n")
        image_path = input("📁 Enter image path (or 'quit' to exit): ").strip()
        
        if image_path.lower() in ['quit', 'q', 'exit']:
            print("\n👋 Goodbye!")
            break
        
        if not image_path:
            print("⚠️  Please enter a valid path")
            continue
        
        success = analyze_pose(image_path)
        
        if success:
            print("\n✨ Analysis complete!")
        
        print("\n" + "-" * 80)


if __name__ == "__main__":
    main()

pose.close()