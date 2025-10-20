import cv2
import mediapipe as mp
from rembg import remove
from PIL import Image
import numpy as np
import os

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

# Load all clothes from 'clothes' folder
clothes_folder = "clothes"
clothes_list = [f for f in os.listdir(clothes_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
current_index = 0

def overlay_image(background, overlay, x, y):
    """Overlay transparent image onto another image."""
    bg = background.convert("RGBA")
    ol = overlay.convert("RGBA")
    bg.paste(ol, (x, y), ol)
    return bg

cap = cv2.VideoCapture(0)

print("Virtual Dressing Room Started!")
print("Press → to change outfit, ← to go back, q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Mirror effect
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    # Remove background
    frame_no_bg = remove(frame)
    frame_pil = Image.fromarray(frame_no_bg).convert("RGBA")

    # Load current outfit
    outfit_path = os.path.join(clothes_folder, clothes_list[current_index])
    outfit = Image.open(outfit_path).convert("RGBA")

    # Get image size
    h, w = frame.shape[:2]

    # Resize outfit to fit upper body
    if result.pose_landmarks:
        landmarks = result.pose_landmarks.landmark
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]

        shoulder_width = int(abs(right_shoulder.x - left_shoulder.x) * w * 2)
        x = int(left_shoulder.x * w - shoulder_width / 4)
        y = int(left_shoulder.y * h)

        outfit_resized = outfit.resize((shoulder_width, int(shoulder_width * 1.2)))
        frame_pil = overlay_image(frame_pil, outfit_resized, x, y)

    # Convert to OpenCV format for display
    display_frame = np.array(frame_pil)
    display_frame = cv2.cvtColor(display_frame, cv2.COLOR_RGBA2BGR)

    cv2.imshow("🪞 Virtual Dressing Room", display_frame)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == 81:  # Left Arrow
        current_index = (current_index - 1) % len(clothes_list)
    elif key == 83:  # Right Arrow
        current_index = (current_index + 1) % len(clothes_list)

cap.release()
cv2.destroyAllWindows()
