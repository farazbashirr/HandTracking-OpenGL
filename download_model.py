"""
Download MediaPipe hand_landmarker.task model file
Required for MediaPipe 0.10.0 HandLandmarker API
"""

import urllib.request
import os

def download_model():
    """Download the hand_landmarker.task model file from multiple sources"""
    model_path = "hand_landmarker.task"
    
    if os.path.exists(model_path):
        print(f"✓ Model already exists at {model_path}")
        return True
    
    # Try multiple URLs
    urls = [
        "https://storage.googleapis.com/mediapipe-assets/hand_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker.task",
        "https://storage.googleapis.com/mediapipe-test-assets/hand_landmarker.task",
    ]
    
    print(f"Downloading hand_landmarker.task model...")
    
    for model_url in urls:
        print(f"Trying: {model_url}")
        try:
            urllib.request.urlretrieve(model_url, model_path)
            print(f"✓ Successfully downloaded model to {model_path}")
            print(f"✓ File size: {os.path.getsize(model_path) / (1024*1024):.2f} MB")
            return True
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            continue
    
    print(f"\n✗ Could not download from any source")
    print(f"Please download manually from:")
    print(f"  https://storage.googleapis.com/mediapipe-assets/hand_landmarker.task")
    print(f"And place 'hand_landmarker.task' in the project directory")
    return False

if __name__ == "__main__":
    success = download_model()
    if success:
        print("\nReady to run hand tracking scripts!")
    else:
        print("\nTo proceed, download the model file manually.")
