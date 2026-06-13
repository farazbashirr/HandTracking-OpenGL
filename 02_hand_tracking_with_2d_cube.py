"""
Hand Detection with Index Finger Tracking and 2D Cube Following
- Detects both hands
- Draws green lines connecting fingers
- Draws red dots on fingertips
- Tracks index finger tip coordinates
- Draws a 3D-like cube (using OpenCV rectangles) that follows the index finger tip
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

# Define hand landmarks connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index finger
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle finger
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring finger
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (5, 9), (9, 13), (13, 17)  # Connect across fingers
]

# Index finger tip is landmark 8
INDEX_FINGER_TIP = 8

def draw_3d_cube(frame, center_x, center_y, size=50):
    """Draw a 3D-like cube centered at (center_x, center_y)"""
    # Front face (blue)
    pt1 = (center_x - size, center_y - size)
    pt2 = (center_x + size, center_y - size)
    pt3 = (center_x + size, center_y + size)
    pt4 = (center_x - size, center_y + size)
    
    # Back face (offset for 3D effect, darker blue)
    offset = 15
    pt5 = (center_x - size + offset, center_y - size + offset)
    pt6 = (center_x + size + offset, center_y - size + offset)
    pt7 = (center_x + size + offset, center_y + size + offset)
    pt8 = (center_x - size + offset, center_y + size + offset)
    
    # Draw front face (bright blue)
    cv2.rectangle(frame, pt1, pt3, (255, 200, 0), 2)  # Cyan rectangle
    
    # Draw back face (darker)
    cv2.rectangle(frame, pt5, pt7, (200, 150, 0), 1)  # Darker cyan
    
    # Draw connecting lines for 3D effect
    cv2.line(frame, pt1, pt5, (200, 150, 0), 1)
    cv2.line(frame, pt2, pt6, (200, 150, 0), 1)
    cv2.line(frame, pt3, pt7, (200, 150, 0), 1)
    cv2.line(frame, pt4, pt8, (200, 150, 0), 1)
    
    # Draw center point
    cv2.circle(frame, (center_x, center_y), 3, (0, 255, 255), -1)

# Open webcam
cap = cv2.VideoCapture(0)

# Get frame dimensions
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Hand Tracking with Cube Following Started!")
print("Position your index finger to move the cube")
print("Press 'q' to quit")

finger_history = []  # Store recent finger positions for smoothing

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
    
    index_finger_pos = None
    
    # Draw hand landmarks
    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            # Get landmark coordinates
            landmarks = []
            for lm in hand_landmarks:
                x = int(lm.x * frame_width)
                y = int(lm.y * frame_height)
                landmarks.append((x, y))
            
            # Get index finger tip position (landmark 8)
            if INDEX_FINGER_TIP < len(landmarks):
                index_finger_pos = landmarks[INDEX_FINGER_TIP]
            
            # Draw green lines connecting fingers
            for connection in HAND_CONNECTIONS:
                start_idx, end_idx = connection
                start_pos = landmarks[start_idx]
                end_pos = landmarks[end_idx]
                cv2.line(frame, start_pos, end_pos, (0, 255, 0), 2)  # Green lines
            
            # Draw red dots on fingertips
            for i, (x, y) in enumerate(landmarks):
                # Highlight index finger tip in bright yellow
                if i == INDEX_FINGER_TIP:
                    cv2.circle(frame, (x, y), 7, (0, 255, 255), -1)  # Bright yellow
                else:
                    cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)  # Red dots
    
    # Draw cube following index finger tip
    if index_finger_pos:
        finger_history.append(index_finger_pos)
        # Keep only last 5 positions for smoothing
        if len(finger_history) > 5:
            finger_history.pop(0)
        
        # Calculate smoothed position
        avg_x = int(np.mean([pos[0] for pos in finger_history]))
        avg_y = int(np.mean([pos[1] for pos in finger_history]))
        
        draw_3d_cube(frame, avg_x, avg_y, size=40)
        
        # Display finger coordinates
        cv2.putText(frame, f"Index Finger: ({index_finger_pos[0]}, {index_finger_pos[1]})", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    # Display instructions
    cv2.putText(frame, "Move index finger to control the cube", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    cv2.putText(frame, "Press 'q' to quit", (10, frame_height - 10), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    # Show frame
    cv2.imshow('Hand Tracking with Cube', frame)
    
    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
hand_landmarker_detector.close()
print("Hand tracking stopped.")
