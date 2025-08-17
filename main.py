import cv2
import mediapipe as mp
import pygame
import time
import math
import os

# ---------------- AUDIO SETUP ----------------
pygame.mixer.init()
POLYPHONY = 12                    # how many overlapping sounds allowed
pygame.mixer.set_num_channels(POLYPHONY)

# round-robin channel stealing if needed
_channel_index = 0

def _next_channel():
    global _channel_index
    ch = pygame.mixer.Channel(_channel_index)
    _channel_index = (_channel_index + 1) % pygame.mixer.get_num_channels()
    return ch

cooldown_time = 0.4               # per-file cooldown (seconds)
last_played_map = {}              # {filepath: last_play_time}
sound_cache = {}                  # {filepath: pygame.mixer.Sound}
current_volume = 0.5              # global volume (0.0-1.0)

def get_sound(path):
    s = sound_cache.get(path)
    if s is None:
        s = pygame.mixer.Sound(path)
        sound_cache[path] = s
    return s

def set_all_channels_volume(vol):
    """Apply volume to all channels so current sounds are affected."""
    vol = max(0.0, min(1.0, vol))
    for i in range(pygame.mixer.get_num_channels()):
        pygame.mixer.Channel(i).set_volume(vol)

def play_file_polyphonic(path):
    """Play a file polyphonically with cooldown per file."""
    global current_volume, last_played_map
    now = time.time()
    last = last_played_map.get(path, 0.0)
    if now - last < cooldown_time:
        return  # throttle same-file retrigger
    s = get_sound(path)

    # find a free channel
    ch = pygame.mixer.find_channel()
    if ch is None:
        # if none free, steal with our round-robin
        ch = _next_channel()
        ch.stop()

    ch.set_volume(current_volume)
    ch.play(s)
    last_played_map[path] = now

# ---------------- UTILS ----------------
def distance(lm1, lm2):
    return math.hypot(lm1.x - lm2.x, lm1.y - lm2.y)

# pixel distance for ratio calculation
def landmark_dist_px(lm1, lm2, w, h):
    return math.hypot((lm1.x - lm2.x) * w, (lm1.y - lm2.y) * h)

# ratio-based pinch detection (thumb tip vs index tip, normalized by hand size)
PINCH_RATIO_THRESHOLD = 0.28  # tune 0.18..0.35 as needed

def is_pinch(hand_landmarks, w, h, thresh=PINCH_RATIO_THRESHOLD):
    thumb = hand_landmarks.landmark[4]
    index = hand_landmarks.landmark[8]
    raw_dist_px = landmark_dist_px(thumb, index, w, h)

    # reference distance: wrist (0) -> middle_finger_mcp (9)
    ref_a = hand_landmarks.landmark[0]
    ref_b = hand_landmarks.landmark[9]
    ref_dist_px = landmark_dist_px(ref_a, ref_b, w, h)
    # avoid division by tiny numbers
    if ref_dist_px < 1.0:
        ref_dist_px = 1.0

    ratio = raw_dist_px / ref_dist_px
    return (ratio <= thresh, ratio, raw_dist_px, ref_dist_px)

# ---------------- MEDIAPIPE SETUP ----------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

webcam_index = 0
cap = cv2.VideoCapture(webcam_index)
# Map gestures (finger states) to chord files and note files
# finger_states index order = [index, middle, ring, pinky] where 0=open,1=closed
CHORD_MAP = {
    (1, 0, 0, 0): "./chords/G_chord.wav",
    (0, 1, 0, 0): "./chords/D_chord.wav",
    (0, 0, 1, 0): "./chords/Em_chord.wav",
    (0, 0, 0, 1): "./chords/C_chord.wav",
}
NOTE_MAP = {
    (1, 0, 0, 0): "./chords/bass.wav",
    (0, 1, 0, 0): "./chords/snare.wav",
    (0, 0, 1, 0): "./chords/hihat.wav",
    (0, 0, 0, 1): "./chords/cymbal.wav",
}

# ---------------- VOLUME MAPPING (Right hand) ----------------
SENSITIVITY = 2        # 1.0 = same as before, >1 = faster/more sensitive, <1 = less sensitive
BASE_SMOOTH = 0.3       # base smoothing for tiny movements (0 = no smoothing)
ADAPTIVE_GAIN = 3      # how much smoothing is reduced for large deltas

def wrist_y_to_volume_sensitive(wy, sensitivity=SENSITIVITY):
    """
    Map wrist.y -> volume with a linear sensitivity multiplier around center=0.5.
    Middle (0.5) => 0.5. Raising (wy < 0.5) increases volume.
    We compute the offset from center and multiply it by sensitivity, then clamp.
    """
    offset = 0.6 - wy                  # positive when hand is above center
    vol = 0.6 + offset * sensitivity   # scale offset
    return max(0.0, min(1.0, vol))

def smooth_adaptive(prev, target, base_smooth=BASE_SMOOTH, adaptive_gain=ADAPTIVE_GAIN):
    """
    Adaptive smoothing: if the change is large, increase the smoothing alpha
    (i.e., reduce smoothing / update faster). Returns new smoothed value.
    """
    delta = abs(target - prev)
    # alpha should increase with delta: for tiny deltas use base_smooth,
    # for large deltas approach 1.0 (no smoothing).
    alpha = min(1.0, base_smooth + adaptive_gain * delta)
    # simple exponential smoothing step
    return prev * (1 - alpha) + target * alpha

SMOOTHING_ALPHA = 0.25
def smooth_volume(prev, new):
    return prev * (1 - SMOOTHING_ALPHA) + new * SMOOTHING_ALPHA

# ---------------- MODE STATE ----------------
# left hand controls this boolean via pinch
note_mode = False  # False = chord mode, True = note mode

with mp_hands.Hands(static_image_mode=False,
                    max_num_hands=2,
                    min_detection_confidence=0.6,
                    min_tracking_confidence=0.6) as hands:

    while True:
        ret, frame = cap.read()
        if not ret: break
        if webcam_index == 0:
            frame = cv2.flip(frame, 1)     # mirror so movement feels natural
        elif webcam_index == 1:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            frame = cv2.flip(frame, 1)     # mirror so movement feels natural
            
        h, w, _ = frame.shape

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        # default: left hand not pinched (mode remains as previous)
        left_pinch = False

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                label = handedness.classification[0].label  # 'Left' or 'Right'

                # compute finger states for index/middle/ring/pinky
                tips = [8, 12, 16, 20]
                finger_states = []
                for idx in tips:
                    tip_y = hand_landmarks.landmark[idx].y
                    pip_y = hand_landmarks.landmark[idx - 2].y
                    finger_states.append(0 if tip_y < pip_y else 1)  # 0=open,1=closed

                # ----- RIGHT HAND: triggers playback and volume controlled by right wrist -----
                if label == 'Right':
                    # update volume from right wrist height
                    wrist = hand_landmarks.landmark[0]
                    wy = wrist.y
                    target_vol = wrist_y_to_volume_sensitive(wy)         # more sensitive mapping
                    current_volume = smooth_adaptive(current_volume, target_vol)  # adapt smoothing to movement
                    set_all_channels_volume(current_volume)

                    # display volume and bar
                    vol_text = f"Vol: {current_volume:.2f}"
                    cv2.putText(frame, vol_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    bar_x = 50
                    bar_top = int(h * 0.05)
                    bar_bottom = int(h * 0.95)
                    bar_h = bar_bottom - bar_top
                    fill = int((1.0 - wy) * bar_h)
                    cv2.rectangle(frame, (bar_x-10, bar_top), (bar_x+10, bar_bottom), (50,50,50), 2)
                    cv2.rectangle(frame, (bar_x-10, bar_bottom - fill), (bar_x+10, bar_bottom), (0,255,0), -1)

                    # RIGHT HAND triggers sounds depending on current mode (set by left hand)
                    fs_tuple = tuple(finger_states)
                    if note_mode:
                        if fs_tuple in NOTE_MAP:
                            play_file_polyphonic(NOTE_MAP[fs_tuple])
                    else:
                        if fs_tuple in CHORD_MAP:
                            play_file_polyphonic(CHORD_MAP[fs_tuple])

                # ----- LEFT HAND: only toggle mode via pinch; DO NOT PLAY SOUND -----
                elif label == 'Left':
                    pinched, pinch_ratio, pinch_px, ref_px = is_pinch(hand_landmarks, w, h, PINCH_RATIO_THRESHOLD)
                    left_pinch = pinched
                    # update global mode variable
                    note_mode = left_pinch  # pinched -> NOTE mode; open -> CHORD mode

                    # display mode on screen
                    if note_mode:
                        cv2.putText(frame, "Left: NOTE mode (pinched)", (10, h-60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2)
                    else:
                        cv2.putText(frame, "Left: CHORD mode (open)", (10, h-60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

                    # visualize pinch distance & debug ratio
                    thumb_tip = hand_landmarks.landmark[4]
                    index_tip = hand_landmarks.landmark[8]
                    x1, y1 = int(thumb_tip.x*w), int(thumb_tip.y*h)
                    x2, y2 = int(index_tip.x*w), int(index_tip.y*h)
                    cv2.line(frame, (x1,y1), (x2,y2), (200,200,200), 2)
                    cv2.circle(frame, (x1,y1), 6, (0,255,255) if left_pinch else (100,100,100), -1)
                    cv2.circle(frame, (x2,y2), 6, (0,255,255) if left_pinch else (100,100,100), -1)
                    cv2.putText(frame, f"pinch_ratio: {pinch_ratio:.3f}", (10, h-30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)

        # show frame
        cv2.imshow("Hand Music - Right=play | Left=mode (pinch toggles)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
