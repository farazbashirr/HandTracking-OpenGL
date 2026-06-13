"""
Test script to understand the correct MediaPipe 0.10.35 API
"""

import mediapipe as mp
from mediapipe.tasks.python.vision import hand_landmarker

# Print available attributes
print("Hand Landmarker module contents:")
attrs = dir(hand_landmarker)
for attr in sorted(attrs):
    if not attr.startswith('_'):
        print(f"  - {attr}")

# Check for RunningMode
if hasattr(hand_landmarker, 'RunningMode'):
    print("\n✓ RunningMode available")

# Check for HandLandmarkerOptions
if hasattr(hand_landmarker, 'HandLandmarkerOptions'):
    print("✓ HandLandmarkerOptions available")

# Check for HandLandmarker
if hasattr(hand_landmarker, 'HandLandmarker'):
    print("✓ HandLandmarker available")
