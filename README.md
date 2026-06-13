# Hand Tracking Project

This project provides three progressive levels of hand tracking using MediaPipe, OpenCV, and PyOpenGL.

## Installed Libraries

- **mediapipe**: Hand detection and landmark tracking
- **opencv-python**: Image processing and visualization
- **numpy**: Numerical operations
- **PyOpenGL**: 3D graphics rendering
- **pygame**: OpenGL window management

## Python Scripts

### 1. `01_basic_hand_detection.py` - Basic Hand Detection
**Features:**
- Detects both hands using MediaPipe
- Draws green lines connecting finger joints (skeleton visualization)
- Draws red dots on all 21 hand landmarks (fingertips, joints, palm)
- Displays landmark numbers for reference
- Shows live webcam feed

**How to Run:**
```bash
d:/Projects/HandTracking/.venv/Scripts/python.exe 01_basic_hand_detection.py
```

**Controls:**
- Press 'q' to quit

**Use Case:** Best for understanding hand landmarks and finger connections

---

### 2. `02_hand_tracking_with_2d_cube.py` - Finger Tracking with 2D Cube
**Features:**
- All features from Script 1
- Specifically tracks the **index finger tip** (highlighted in bright yellow)
- Displays index finger coordinates in real-time
- Draws a 3D-like cube (using 2D rectangles and lines) at the index finger tip position
- Smooth finger tracking with position averaging
- Cube size: 40 pixels, follows finger with smoothing

**How to Run:**
```bash
d:/Projects/HandTracking/.venv/Scripts/python.exe 02_hand_tracking_with_2d_cube.py
```

**Controls:**
- Move your index finger to control the cube position
- Press 'q' to quit

**Use Case:** Great for gesture recognition and 2D interactive applications

---

### 3. `03_3d_cube_with_opengl.py` - Full 3D OpenGL Cube
**Features:**
- **Dual windows:**
  - Left: OpenCV webcam window with hand skeleton visualization
  - Right: 3D OpenGL rendering window
- **Real-time 3D cube:**
  - Rendered using PyOpenGL with proper perspective and lighting
  - 6 colored faces with semi-transparency
  - Rotating continuously for visual feedback
  - Scales based on number of detected hands
- **Hand position control:**
  - Cube moves in real-time based on index finger position
  - Position normalized to OpenGL 3D space
  - Smooth continuous movement
- **Additional visual feedback:**
  - Reference grid in the background
  - Black wireframe edges on cube faces
  - Position coordinates displayed in webcam window

**How to Run:**
```bash
d:/Projects/HandTracking/.venv/Scripts/python.exe 03_3d_cube_with_opengl.py
```

**Controls:**
- Move your index finger to move the 3D cube in X and Y axes
- Show 2 hands to increase the cube size
- Close either window or press 'q' to quit

**Use Case:** Advanced interactive 3D applications, gaming, augmented reality prototypes

---

## Hand Landmarks Reference

MediaPipe defines 21 landmarks per hand:

**Thumb:** 1, 2, 3, 4  
**Index Finger:** 5, 6, 7, 8 (Tip is 8)  
**Middle Finger:** 9, 10, 11, 12  
**Ring Finger:** 13, 14, 15, 16  
**Pinky:** 17, 18, 19, 20  
**Palm:** 0 (wrist)

---

## Troubleshooting

### Webcam not detected
- Check if webcam permissions are granted
- Try changing camera index: `cap = cv2.VideoCapture(1)` instead of 0

### Hand detection not working
- Ensure good lighting
- Keep hands fully visible in frame
- Adjust `min_detection_confidence` in the code (default: 0.5)

### OpenGL errors
- Make sure graphics drivers are updated
- On Windows, you might need Visual C++ redistributables
- If OpenGL window is black, try moving your hand

### Performance issues
- Reduce frame resolution in OpenCV
- Lower FPS in OpenGL (change `clock.tick(60)` to lower value)
- Close other applications consuming GPU

---

## Customization Ideas

1. **Add hand gestures detection** - Recognize thumbs up, peace sign, etc.
2. **Record hand movements** - Save tracking data for ML training
3. **Add sound effects** - Play audio when cube is touched by finger
4. **Multiple cubes** - Track both hands with separate cubes
5. **Game integration** - Use hand tracking for game controls
6. **Data export** - Save landmark coordinates to CSV for analysis

---

## Performance Notes

- **Script 1:** ~30 FPS on standard webcam
- **Script 2:** ~25-30 FPS (added cube drawing)
- **Script 3:** ~30 FPS on both windows (multithreaded)

Adjust detection/tracking confidence for better performance:
- Lower confidence = faster but less accurate
- Higher confidence = slower but more reliable

---

## Next Steps

1. Start with `01_basic_hand_detection.py` to see hand landmarks
2. Move to `02_hand_tracking_with_2d_cube.py` to track finger movement
3. Explore `03_3d_cube_with_opengl.py` for advanced 3D visualization
4. Experiment with modifications and add your own features!

Enjoy your hand tracking project! 🎯👋
