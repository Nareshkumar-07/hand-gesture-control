import cv2
import mediapipe as mp
import pyautogui
import time

# ─── Settings ───────────────────────────────────────────────────────────────
SMOOTHING       = 5       # Higher = smoother but slower cursor movement
CLICK_DISTANCE  = 30      # Pixel distance between thumb & index tip to trigger click
SCROLL_SPEED    = 20      # How fast scrolling works
# ────────────────────────────────────────────────────────────────────────────

pyautogui.FAILSAFE = False  # Prevents crash when mouse hits screen corner

mp_hands    = mp.solutions.hands
mp_draw     = mp.solutions.drawing_utils
hands_model = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)

cap = cv2.VideoCapture(0)
screen_w, screen_h = pyautogui.size()
cam_w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
cam_h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Smoothing buffers
prev_x, prev_y = 0, 0
smooth_x, smooth_y = 0, 0

# State trackers
clicking        = False
last_click_time = 0
last_scroll_y   = None
scroll_cooldown = 0

print("=" * 50)
print("  ✋ Hand Gesture Mouse Control — Running!")
print("=" * 50)
print("  👆 INDEX FINGER  → Move cursor")
print("  🤏 PINCH (thumb + index) → Left Click")
print("  ✌️  TWO FINGERS UP + move up/down → Scroll")
print("  Press Q in the camera window to QUIT")
print("=" * 50)

def fingers_up(lm, hand_label):
    """Returns list of booleans: [thumb, index, middle, ring, pinky]"""
    tips   = [4, 8, 12, 16, 20]
    joints = [3, 6, 10, 14, 18]
    up = []

    # Thumb (horizontal check, flip for left hand)
    if hand_label == "Right":
        up.append(lm[tips[0]].x < lm[joints[0]].x)
    else:
        up.append(lm[tips[0]].x > lm[joints[0]].x)

    # Other fingers (vertical check)
    for i in range(1, 5):
        up.append(lm[tips[i]].y < lm[joints[i]].y)

    return up


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame   = cv2.flip(frame, 1)           # Mirror so it feels natural
    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands_model.process(rgb)

    info_text = "No hand detected"

    if results.multi_hand_landmarks:
        for hand_lm, hand_info in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):
            lm         = hand_lm.landmark
            hand_label = hand_info.classification[0].label

            mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

            up = fingers_up(lm, hand_label)

            # ── Landmark pixel positions ──────────────────────────────────
            index_tip  = lm[8]
            thumb_tip  = lm[4]
            middle_tip = lm[12]

            ix = int(index_tip.x * cam_w)
            iy = int(index_tip.y * cam_h)
            tx = int(thumb_tip.x * cam_w)
            ty = int(thumb_tip.y * cam_h)
            mx = int(middle_tip.x * cam_w)
            my = int(middle_tip.y * cam_h)

            pinch_dist = ((ix - tx) ** 2 + (iy - ty) ** 2) ** 0.5

            # ── SCROLL: index + middle fingers up, others down ────────────
            if up[1] and up[2] and not up[3] and not up[4]:
                mid_y = int(lm[12].y * cam_h)
                if last_scroll_y is not None and scroll_cooldown <= 0:
                    delta = last_scroll_y - mid_y
                    if abs(delta) > 5:
                        pyautogui.scroll(int(delta / SCROLL_SPEED))
                        scroll_cooldown = 2
                last_scroll_y = mid_y
                info_text = "✌️  SCROLL mode"
                cv2.circle(frame, (mx, my), 10, (255, 165, 0), cv2.FILLED)

            # ── MOVE: only index finger up ────────────────────────────────
            elif up[1] and not up[2]:
                last_scroll_y = None
                # Map camera coords → screen coords
                target_x = int(index_tip.x * screen_w)
                target_y = int(index_tip.y * screen_h)

                # Smooth movement
                smooth_x = prev_x + (target_x - prev_x) / SMOOTHING
                smooth_y = prev_y + (target_y - prev_y) / SMOOTHING
                prev_x, prev_y = smooth_x, smooth_y

                pyautogui.moveTo(int(smooth_x), int(smooth_y))
                info_text = "👆 MOVE cursor"
                cv2.circle(frame, (ix, iy), 10, (0, 255, 0), cv2.FILLED)

                # ── CLICK: pinch thumb + index ────────────────────────────
                now = time.time()
                if pinch_dist < CLICK_DISTANCE:
                    if not clicking and (now - last_click_time) > 0.5:
                        pyautogui.click()
                        clicking        = True
                        last_click_time = now
                        info_text = "🤏 CLICK!"
                        cv2.circle(frame, (ix, iy), 20, (0, 0, 255), cv2.FILLED)
                else:
                    clicking = False
            else:
                last_scroll_y = None

            if scroll_cooldown > 0:
                scroll_cooldown -= 1

    # ── HUD overlay ───────────────────────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (cam_w, 40), (0, 0, 0), cv2.FILLED)
    cv2.putText(frame, info_text, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 200), 2)
    cv2.putText(frame, "Press Q to quit", (cam_w - 160, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

    cv2.imshow("Hand Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Gesture control stopped.")
