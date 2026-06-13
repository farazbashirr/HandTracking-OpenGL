"""
Dual-Hand 3D Tracking with PyOpenGL Cube
- Detects BOTH hands simultaneously using MediaPipe
- LEFT hand index finger: Anchor point - controls cube position (X, Y)
- RIGHT hand index finger: Control point - calculates angle for cube rotation
- Renders a 3D OpenGL cube with real-time rotation based on hand angle
- Smooth angle averaging prevents jittery rotation
- Uses OpenCV for hand detection and PyOpenGL for 3D rendering
"""

import cv2
import mediapipe as mp
from mediapipe.tasks.python.vision import hand_landmarker
from mediapipe.tasks.python.core.base_options import BaseOptions
import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *
import pygame
from pygame.locals import *
import threading
import time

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

# Global variables for hand position and rotation
hand_position = [0.0, 0.0, -5.0]  # X, Y, Z position of cube
hand_position_lock = threading.Lock()
rotation_angle = [0.0, 0.0, 0.0]  # Rotation angles for cube
angle_history = []  # For smoothing hand angle calculation
hand_angle = 0.0  # Calculated angle between both hands
left_hand_pos = None  # Left hand index finger position
right_hand_pos = None  # Right hand index finger position
cube_scale = 1.0
running = True

# Define hand landmarks connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index finger
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle finger
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring finger
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (5, 9), (9, 13), (13, 17)  # Connect across fingers
]

INDEX_FINGER_TIP = 8

def hand_tracking_thread():
    """Thread for running hand detection"""
    global hand_position, cube_scale, running, hand_angle, left_hand_pos, right_hand_pos, angle_history
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print("Hand tracking thread started")
    
    while running:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect hands
        detection_result = hand_landmarker_detector.detect(mp_image)
        
        if detection_result.hand_landmarks and detection_result.handedness:
            hand_count = len(detection_result.hand_landmarks)
            
            # Update cube scale based on number of hands detected
            with hand_position_lock:
                cube_scale = 0.5 + hand_count * 0.3
            
            # Separate left and right hands
            temp_left_pos = None
            temp_right_pos = None
            
            for hand_idx, (hand_landmarks, handedness) in enumerate(zip(detection_result.hand_landmarks, detection_result.handedness)):
                # Get hand label (Left or Right)
                hand_label = handedness[0].category_name
                
                # Get index finger tip position (landmark 8)
                index_finger = hand_landmarks[INDEX_FINGER_TIP]
                index_pos = (index_finger.x, index_finger.y)  # Normalized coordinates
                
                if hand_label == "Left":
                    temp_left_pos = index_pos
                else:  # "Right"
                    temp_right_pos = index_pos
                
                # Draw hand tracking window
                landmarks_2d = []
                for lm in hand_landmarks:
                    x = int(lm.x * frame_width)
                    y = int(lm.y * frame_height)
                    landmarks_2d.append((x, y))
                
                # Draw hand skeleton
                for connection in HAND_CONNECTIONS:
                    start_idx, end_idx = connection
                    cv2.line(frame, landmarks_2d[start_idx], landmarks_2d[end_idx], (0, 255, 0), 2)
                
                # Draw hand label
                label_color = (255, 200, 0) if hand_label == "Left" else (0, 200, 255)
                cv2.putText(frame, hand_label + " Hand", (landmarks_2d[0][0] - 40, landmarks_2d[0][1] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, label_color, 2)
                
                # Highlight index finger tip
                if INDEX_FINGER_TIP < len(landmarks_2d):
                    x, y = landmarks_2d[INDEX_FINGER_TIP]
                    cv2.circle(frame, (x, y), 8, label_color, -1)
                
                # Draw all landmarks
                for i, (x, y) in enumerate(landmarks_2d):
                    color = label_color if i == INDEX_FINGER_TIP else (0, 0, 255)
                    cv2.circle(frame, (x, y), 5, color, -1)
            
            # Update global hand positions
            left_hand_pos = temp_left_pos
            right_hand_pos = temp_right_pos
            
            # Calculate angle between both hands if both are detected
            if left_hand_pos and right_hand_pos:
                left_x, left_y = left_hand_pos
                right_x, right_y = right_hand_pos
                
                # Calculate angle using atan2
                angle_rad = np.arctan2(right_y - left_y, right_x - left_x)
                angle_deg = np.degrees(angle_rad)
                
                # Add to history for smoothing
                angle_history.append(angle_deg)
                if len(angle_history) > 10:  # Keep last 10 frames
                    angle_history.pop(0)
                
                # Calculate smoothed angle
                smoothed_angle = np.mean(angle_history)
                
                with hand_position_lock:
                    hand_angle = smoothed_angle
                    # Use left hand position as anchor for cube movement
                    x_normalized = (1.0 - left_x) * 3.0 - 1.5
                    y_normalized = (1.0 - left_y) * 3.0 - 1.5
                    hand_position[0] = x_normalized
                    hand_position[1] = y_normalized
            elif left_hand_pos:
                # If only left hand, use it for position
                left_x, left_y = left_hand_pos
                x_normalized = (1.0 - left_x) * 3.0 - 1.5
                y_normalized = (1.0 - left_y) * 3.0 - 1.5
                
                with hand_position_lock:
                    hand_position[0] = x_normalized
                    hand_position[1] = y_normalized
            elif right_hand_pos:
                # If only right hand, use it for position
                right_x, right_y = right_hand_pos
                x_normalized = (1.0 - right_x) * 3.0 - 1.5
                y_normalized = (1.0 - right_y) * 3.0 - 1.5
                
                with hand_position_lock:
                    hand_position[0] = x_normalized
                    hand_position[1] = y_normalized
        
        cv2.putText(frame, "Dual-Hand 3D Cube Control:", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.putText(frame, "Left Hand (Anchor): Position controls cube X,Y", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
        cv2.putText(frame, "Right Hand (Control): Angle rotates cube", (10, 85), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        cv2.putText(frame, "Cube Rotation: {:.1f} deg".format(hand_angle), (10, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, "Use 'q' to quit or close OpenGL window", (10, frame_height - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        cv2.imshow('Hand Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    hand_landmarker_detector.close()
    print("Hand tracking thread ended")

def draw_cube():
    """Draw a 3D cube using OpenGL"""
    # Define cube vertices
    vertices = [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5]
    ]
    
    # Define cube edges
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # Back face
        (4, 5), (5, 6), (6, 7), (7, 4),  # Front face
        (0, 4), (1, 5), (2, 6), (3, 7)   # Connecting edges
    ]
    
    # Define cube faces with colors
    faces = [
        ([0, 1, 2, 3], (0.2, 0.2, 1.0)),   # Back - Blue
        ([4, 5, 6, 7], (0.2, 1.0, 0.2)),   # Front - Green
        ([0, 1, 5, 4], (1.0, 0.2, 0.2)),   # Bottom - Red
        ([2, 3, 7, 6], (1.0, 1.0, 0.2)),   # Top - Yellow
        ([0, 3, 7, 4], (1.0, 0.2, 1.0)),   # Left - Magenta
        ([1, 2, 6, 5], (0.2, 1.0, 1.0))    # Right - Cyan
    ]
    
    # Draw filled faces with slight transparency effect
    glBegin(GL_QUADS)
    for face, color in faces:
        glColor4f(color[0], color[1], color[2], 0.6)
        for vertex_idx in face:
            glVertex3fv(vertices[vertex_idx])
    glEnd()
    
    # Draw edges in black for definition
    glLineWidth(2.0)
    glColor3f(0, 0, 0)
    glBegin(GL_LINES)
    for edge in edges:
        for vertex_idx in edge:
            glVertex3fv(vertices[vertex_idx])
    glEnd()

def display():
    """OpenGL display function"""
    global rotation_angle, cube_scale, hand_position, hand_angle
    
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glLoadIdentity()
    
    # Apply hand position offset
    with hand_position_lock:
        glTranslatef(hand_position[0], hand_position[1], hand_position[2])
        # Use calculated hand angle for rotation (Y-axis)
        rotation_angle[1] = hand_angle
        # Auto-rotate X and Z for visual effect (slower)
        rotation_angle[0] += 0.3
        rotation_angle[2] += 0.2
    
    # Apply rotations - controlled by hand angle on Y axis
    glRotatef(rotation_angle[0], 1, 0, 0)
    glRotatef(rotation_angle[1], 0, 1, 0)  # Primary control from hand angle
    glRotatef(rotation_angle[2], 0, 0, 1)
    
    # Apply scale
    glScalef(cube_scale, cube_scale, cube_scale)
    
    # Draw the cube
    draw_cube()
    
    # Draw reference grid
    glLineWidth(1.0)
    glColor3f(0.5, 0.5, 0.5)
    glBegin(GL_LINES)
    grid_size = 3
    for i in range(-grid_size, grid_size + 1):
        glVertex3f(i, -grid_size, -4)
        glVertex3f(i, grid_size, -4)
        glVertex3f(-grid_size, i, -4)
        glVertex3f(grid_size, i, -4)
    glEnd()
    
    pygame.display.flip()

def reshape(width, height):
    """Handle window reshape"""
    if height == 0:
        height = 1
    glViewport(0, 0, width, height)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45, (width / height), 0.1, 50.0)
    glMatrixMode(GL_MODELVIEW)

def init_opengl():
    """Initialize OpenGL settings"""
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glClearColor(0.1, 0.1, 0.15, 1.0)  # Dark blue background
    glMatrixMode(GL_PROJECTION)
    gluPerspective(45, (800 / 600), 0.1, 50.0)
    glMatrixMode(GL_MODELVIEW)

def main():
    """Main OpenGL rendering loop"""
    global running
    
    # Initialize Pygame
    pygame.init()
    display_size = (800, 600)
    pygame.display.set_mode(display_size, DOUBLEBUF | OPENGL)
    pygame.display.set_caption("3D Hand Tracking - Move the cube with your hand!")
    
    # Initialize OpenGL
    init_opengl()
    
    # Start hand tracking thread
    tracking_thread = threading.Thread(target=hand_tracking_thread, daemon=True)
    tracking_thread.start()
    
    clock = pygame.time.Clock()
    
    print("\nDual-Hand 3D Cube Control System:")
    print("- LEFT hand index finger: Controls cube position (X, Y)")
    print("- RIGHT hand index finger: Rotate cube based on angle between hands")
    print("- Both hands detected: Cube scales up automatically")
    print("- Smooth averaging applied for stable rotation")
    print("- Close window or press 'q' in webcam window to quit")
    print("\nStarting 3D rendering...")
    
    try:
        while running:
            for event in pygame.event.get():
                if event.type == QUIT:
                    running = False
                elif event.type == KEYDOWN:
                    if event.key == K_ESCAPE or event.key == K_q:
                        running = False
                elif event.type == VIDEORESIZE:
                    reshape(event.w, event.h)
            
            display()
            clock.tick(60)  # 60 FPS
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        running = False
        tracking_thread.join(timeout=2)
        pygame.quit()
        print("Application closed")

if __name__ == "__main__":
    main()
