# virtual_drawing_colors_eraser.py
import cv2
import mediapipe as mp
import numpy as np

# -----------------------
# Mediapipe Hands
# -----------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)

# -----------------------
# Camera & Canvas
# -----------------------
cap = cv2.VideoCapture(0)
canvas = None
prev_x, prev_y = None, None

# -----------------------
# Brush & Eraser settings
# -----------------------
brush_thickness = 8
eraser_thickness = 50

# Predefined colors (BGR)
colors = {
    1: (255, 0, 0),   # Blue
    2: (0, 255, 0),   # Green
    3: (0, 0, 255),   # Red
    4: (0, 255, 255), # Yellow
    5: (255, 0, 255), # Magenta
}

draw_color = colors[1]

# -----------------------
# Function to detect which fingers are up
# -----------------------
def fingers_up(hand_landmarks):
    tips = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky
    fingers = []
    for tip in tips:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers  # [Index, Middle, Ring, Pinky]

# -----------------------
# Main loop
# -----------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        x = int(hand_landmarks.landmark[8].x * w)
        y = int(hand_landmarks.landmark[8].y * h)

        finger_status = fingers_up(hand_landmarks)
        # finger_status = [Index, Middle, Ring, Pinky]
        index_up, middle_up, ring_up, pinky_up = finger_status

        # Select color based on number of fingers up (excluding pinky for erase)
        num_fingers_for_color = sum(finger_status[:3])
        if num_fingers_for_color in colors:
            draw_color = colors[num_fingers_for_color]

        # Draw or erase
        if index_up and not pinky_up:
            # Draw
            cv2.circle(frame, (x, y), brush_thickness, draw_color, -1)
            if prev_x is not None:
                cv2.line(canvas, (prev_x, prev_y), (x, y), draw_color, brush_thickness)
            prev_x, prev_y = x, y

        elif pinky_up:
            # Erase mode
            cv2.circle(frame, (x, y), eraser_thickness, (0, 0, 0), -1)
            if prev_x is not None:
                cv2.line(canvas, (prev_x, prev_y), (x, y), (0, 0, 0), eraser_thickness)
            prev_x, prev_y = x, y

        else:
            prev_x, prev_y = None, None

    else:
        prev_x, prev_y = None, None

    # Merge frame + canvas
    combined = cv2.addWeighted(frame, 0.5, canvas, 0.5, 0)
    cv2.imshow("Virtual Drawing - ESC Exit, C Clear", combined)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    elif key == ord('c'):  # Clear canvas
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

cap.release()
cv2.destroyAllWindows()
