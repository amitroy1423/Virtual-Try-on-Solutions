import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Pose model
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

# Initialize drawing utilities to visualize the pose
mp_drawing = mp.solutions.drawing_utils

# Load the clothing image (transparent PNG)
clothing_image = cv2.imread('tshirt2.png', cv2.IMREAD_UNCHANGED)

# Resize clothing based on body size
def resize_clothing(clothing, scale_width, scale_height):
    return cv2.resize(clothing, (scale_width, scale_height), interpolation=cv2.INTER_AREA)

# Overlay the clothing on the body using pose landmarks
def overlay_clothing(frame, clothing, landmarks):
    # Get relevant body points (e.g., shoulders, waist)
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP]
    right_hip= landmarks[mp_pose.PoseLandmark.RIGHT_HIP]

    # Calculate body width and height in pixels
    shoulder_width = abs((right_shoulder.x - left_shoulder.x)*1.8) * frame.shape[1]
    torso_height = abs((left_hip.y - left_shoulder.y)*1.4) * frame.shape[0]

    # Convert to integer dimensions
    body_width = int(shoulder_width)
    body_height = int(torso_height)

    # Ensure body width and height are positive and within frame bounds
    body_width = max(1, body_width)
    body_height = max(1, body_height)

    # Center the clothing image around the shoulder points
    x_offset = int((left_shoulder.x + right_shoulder.x)/2 * frame.shape[1]) - body_width // 2
    y_offset = int(int(left_shoulder.y * frame.shape[0]) - body_height // 6.5
                   )

    # Ensure clothing fits within frame dimensions
    if x_offset < 0:
        x_offset = 0 
    if y_offset < 0:
        y_offset = 0
    if y_offset + body_height > frame.shape[0]:
        body_height = frame.shape[0] - y_offset
    if x_offset + body_width > frame.shape[1]:
        body_width = frame.shape[1] - x_offset

    # Resize clothing to fit body dimensions
    resized_clothing = resize_clothing(clothing, body_width, body_height)

    # Extract alpha channel from clothing (if available)
    if resized_clothing.shape[2] == 4:
        b, g, r, a = cv2.split(resized_clothing)
        alpha = a / 255.0
        inv_alpha = 1.0 - alpha

        # Overlay clothing on the frame
        for c in range(0, 3):
            frame[y_offset:y_offset + body_height, x_offset:x_offset + body_width, c] = (
                alpha[:, :] * resized_clothing[:, :, c] +
                inv_alpha[:, :] * frame[y_offset:y_offset + body_height, x_offset:x_offset + body_width, c]
            )
    return frame

# Initialize webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from webcam")
        break

    # Flip the image horizontally for a natural mirror view
    frame = cv2.flip(frame, 1)

    # Convert the frame to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Perform pose detection
    results = pose.process(rgb_frame)

    # If pose landmarks are detected
    if results.pose_landmarks:
        # Draw pose landmarks on the frame (for visualization)
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # Extract pose landmarks into a list
        landmarks = results.pose_landmarks.landmark

        # Overlay clothing based on pose landmarks
        frame = overlay_clothing(frame, clothing_image, landmarks)

    # Display the result
    cv2.imshow('Virtual Try-On', frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close windows
cap.release()
cv2.destroyAllWindows()