"""
Basic Hand Detection with MediaPipe 0.10.35 and OpenCV
- Detects both hands
- Draws green lines connecting fingers
- Draws red dots on fingertips
- Shows live webcam window
"""

import cv2
import mediapipe as mp
from mediapipe.tasks.python.vision import hand_landmarker
from mediapipe.tasks.python.core.base_options import BaseOptions
import numpy as np

# Initialize MediaPipe Hand Detection with MediaPipe 0.10.35 API
base_options = BaseOptions(model_asset_path='hand_landmarker.task')
options = hand_landmarker.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
hand_landmarker_detector = hand_landmarker.HandLandmarker.create_from_options(options)

# Define hand landmarks connections (the skeleton structure)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index finger
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle finger
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring finger
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (5, 9), (9, 13), (13, 17)  # Connect across fingers
]

# Open webcam
cap = cv2.VideoCapture(0)

# Get frame dimensions
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Hand Detection Started!")
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame")
        break

    # Flip frame for selfie view
    frame = cv2.flip(frame, 1)
    
    # Convert BGR to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Create MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    # Detect hands
    detection_result = hand_landmarker_detector.detect(mp_image)
    
    # Draw hand landmarks
    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            # Get landmark coordinates
            landmarks = []
            for lm in hand_landmarks:
                x = int(lm.x * frame_width)
                y = int(lm.y * frame_height)
                landmarks.append((x, y))
            
            # Draw green lines connecting fingers
            for connection in HAND_CONNECTIONS:
                start_idx, end_idx = connection
                start_pos = landmarks[start_idx]
                end_pos = landmarks[end_idx]
                cv2.line(frame, start_pos, end_pos, (0, 255, 0), 2)  # Green lines
            
            # Draw red dots on fingertips
            for i, (x, y) in enumerate(landmarks):
                cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)  # Red dots
                # Label landmark number
                cv2.putText(frame, str(i), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Display FPS
    cv2.putText(frame, "Press 'q' to quit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    
    # Show frame
    cv2.imshow('Hand Detection', frame)
    
    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
hand_landmarker_detector.close()
print("Hand detection stopped.")
