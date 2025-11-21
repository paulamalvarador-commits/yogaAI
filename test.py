import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import cv2
import numpy as np

IMAGE_FILE = "image_test/image.jpg"

def draw_landmarks_on_image(rgb_image, detection_result):
    pose_landmarks_list = detection_result.pose_landmarks
    annotated_image = np.copy(rgb_image)

    # Loop through the detected poses to visualize.
    for idx in range(len(pose_landmarks_list)):
        pose_landmarks = pose_landmarks_list[idx]

        # Draw the pose landmarks.
        pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        pose_landmarks_proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) 
            for landmark in pose_landmarks
        ])
        solutions.drawing_utils.draw_landmarks(
            annotated_image,
            pose_landmarks_proto,
            solutions.pose.POSE_CONNECTIONS,
            solutions.drawing_styles.get_default_pose_landmarks_style())
    return annotated_image

# Initialize pose landmarker
base_options = python.BaseOptions(model_asset_path='pose_landmarker.task')
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE)


detector = vision.PoseLandmarker.create_from_options(options)
# Load and process image
image = cv2.imread(IMAGE_FILE)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Detect poses
mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
detection_result = detector.detect(mp_image)

# Draw landmarks
annotated_image = draw_landmarks_on_image(image_rgb, detection_result)

# Display or save result
cv2.imwrite('output_pose.jpg', cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
cv2.imshow('Pose Detection', cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
cv2.waitKey(0)
cv2.destroyAllWindows()

detection_result = detector.detect(mp_image)

# View all landmarks
pose_landmarks_list = detection_result.pose_landmarks

for idx, pose_landmarks in enumerate(pose_landmarks_list):
    print(f"Person {idx}:")
    for landmark_idx, landmark in enumerate(pose_landmarks):
        print(f"  Landmark {landmark_idx}: x={landmark.x:.3f}, y={landmark.y:.3f}, z={landmark.z:.3f}, visibility={landmark.visibility:.3f}")