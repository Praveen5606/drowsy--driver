

import sys
import time

import cv2
import mediapipe as mp
import numpy as np  # noqa: F401  (kept for potential future use / numpy ops)

# ── Optional pygame import (alarm) ────────────────────────────────────────────
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print("[WARNING] pygame is not installed → alarm sound disabled.")
    print("          Install it with:  pip install pygame")

# ── Project modules ───────────────────────────────────────────────────────────
import config
from utils       import calculate_ear, draw_text
from email_alert import send_email_alert


# ══════════════════════════════════════════════════════════════════════════════
# MEDIAPIPE FACE MESH – EYE LANDMARK INDICES
# ══════════════════════════════════════════════════════════════════════════════
#
# Six-point EAR formulation (Soukupová & Čech, 2016) mapped to MediaPipe
# Face Mesh 468-point model.
#
# Point order per eye:
#   p1 – horizontal left corner
#   p2 – upper lid, left of centre
#   p3 – upper lid, right of centre
#   p4 – horizontal right corner
#   p5 – lower lid, right of centre
#   p6 – lower lid, left of centre

RIGHT_EYE_EAR = [33,  160, 158, 133, 153, 144]   # person's RIGHT eye
LEFT_EYE_EAR  = [362, 385, 387, 263, 373, 380]   # person's LEFT  eye

# Full contour index sets – used only for drawing the eye outline
RIGHT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155,
                     133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE_CONTOUR  = [362, 382, 381, 380, 374, 373, 390, 249,
                     263, 466, 388, 387, 386, 385, 384, 398]


# ══════════════════════════════════════════════════════════════════════════════
# ALARM INITIALISATION
# ══════════════════════════════════════════════════════════════════════════════

alarm_loaded  = False
alarm_playing = False

if PYGAME_AVAILABLE:
    try:
        pygame.mixer.init()
        pygame.mixer.music.load(config.ALARM_SOUND_PATH)
        alarm_loaded = True
        print(f"[INFO] Alarm sound loaded: '{config.ALARM_SOUND_PATH}'")
    except FileNotFoundError:
        print(
            f"[WARNING] Alarm file '{config.ALARM_SOUND_PATH}' not found.\n"
            "          Run  python generate_alarm.py  to create a default alarm,\n"
            "          or place your own alarm.wav in the project folder."
        )
    except Exception as exc:
        print(f"[WARNING] Could not load alarm sound: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# WEBCAM INITIALISATION
# ══════════════════════════════════════════════════════════════════════════════

cap = cv2.VideoCapture(0)   # 0 = default system webcam

if not cap.isOpened():
    print(
        "[ERROR] Cannot open webcam.\n"
        "        • Make sure a camera is connected.\n"
        "        • Ensure no other application is using it.\n"
        "        • Try changing the index (e.g. VideoCapture(1))."
    )
    sys.exit(1)

print("[INFO] Webcam opened successfully.")


# ══════════════════════════════════════════════════════════════════════════════
# MEDIAPIPE FACE MESH INITIALISATION
# ══════════════════════════════════════════════════════════════════════════════

mp_face_mesh = mp.solutions.face_mesh
face_mesh    = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,         # enables iris landmarks (468 → 478 points)
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)


# ══════════════════════════════════════════════════════════════════════════════
# STATE VARIABLES
# ══════════════════════════════════════════════════════════════════════════════

eyes_closed_start   = None    # float timestamp 
drowsy_alert_active = False   # True while the drowsiness alert is firing
last_email_time     = 0.0     # epoch time of the last alert email sent
email_sent_episode  = False   # True once email has been sent for current drowsy episode

# FPS tracking
fps_frame_count = 0
fps_tick        = time.time()
current_fps     = 0.0


# ══════════════════════════════════════════════════════════════════════════════
# HELPER  –  start / stop alarm safely
# ══════════════════════════════════════════════════════════════════════════════

def start_alarm():
    """Start looping the alarm if it is not already playing."""
    global alarm_playing
    if alarm_loaded and PYGAME_AVAILABLE and not alarm_playing:
        pygame.mixer.music.play(-1)   # -1 = loop indefinitely
        alarm_playing = True


def stop_alarm():
    """Stop the alarm if it is currently playing."""
    global alarm_playing
    if alarm_loaded and PYGAME_AVAILABLE and alarm_playing:
        pygame.mixer.music.stop()
        alarm_playing = False


# ══════════════════════════════════════════════════════════════════════════════
# HELPER  –  convert normalised landmark to pixel coordinate
# ══════════════════════════════════════════════════════════════════════════════

def landmark_to_pixel(landmark, frame_w, frame_h):
    """Convert a normalised MediaPipe landmark to an integer (x, y) tuple."""
    return (int(landmark.x * frame_w), int(landmark.y * frame_h))


# ══════════════════════════════════════════════════════════════════════════════
# MAIN DETECTION LOOP
# ══════════════════════════════════════════════════════════════════════════════

print("[INFO] Detection running. Press  q  in the video window to quit.\n")

while True:

    # ── 1. Capture frame ──────────────────────────────────────────────────────
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to read frame from webcam. Exiting.")
        break

    frame_h, frame_w = frame.shape[:2]

    # ── 2. FPS calculation (updated every second) ──────────────────────────────
    fps_frame_count += 1
    elapsed = time.time() - fps_tick
    if elapsed >= 1.0:
        current_fps     = fps_frame_count / elapsed
        fps_frame_count = 0
        fps_tick        = time.time()

    # ── 3. Face Mesh inference ─────────────────────────────────────────────────
    # MediaPipe requires an RGB image; we also mark it non-writeable for speed.
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = face_mesh.process(rgb)
    rgb.flags.writeable = True

    # ── 4. Per-frame default values (used when no face is detected) ────────────
    ear_avg     = 0.0
    eye_status  = "NO FACE"
    alert_text  = "NO FACE DETECTED"
    closed_time = 0.0

    # ── 5. Process face landmarks ─────────────────────────────────────────────
    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark   # first face only

        # 5a. Draw eye contour dots for visual feedback
        for idx in RIGHT_EYE_CONTOUR:
            pt = landmark_to_pixel(landmarks[idx], frame_w, frame_h)
            cv2.circle(frame, pt, 1, (0, 255, 255), -1)
        for idx in LEFT_EYE_CONTOUR:
            pt = landmark_to_pixel(landmarks[idx], frame_w, frame_h)
            cv2.circle(frame, pt, 1, (0, 255, 255), -1)

        # 5b. Extract the 6 EAR landmark pixels for each eye
        right_pts = [landmark_to_pixel(landmarks[i], frame_w, frame_h)
                     for i in RIGHT_EYE_EAR]
        left_pts  = [landmark_to_pixel(landmarks[i], frame_w, frame_h)
                     for i in LEFT_EYE_EAR]

        # 5c. Compute EAR and average both eyes
        ear_right = calculate_ear(right_pts)
        ear_left  = calculate_ear(left_pts)
        ear_avg   = (ear_right + ear_left) / 2.0

        # 5d. Eye-open / closed decision
        if ear_avg < config.EAR_THRESHOLD:
            # ── Eyes CLOSED this frame ─────────────────────────────────────────
            eye_status = "CLOSED"

            if eyes_closed_start is None:
                eyes_closed_start = time.time()   # start the closed-eye timer

            closed_time = time.time() - eyes_closed_start

            # 5e. Drowsiness trigger: eyes closed long enough?
            if closed_time >= config.DROWSY_SECONDS:
                drowsy_alert_active = True
                alert_text          = "DROWSINESS DETECTED"

                # Start alarm once; don't restart on every frame
                start_alarm()

                # Send email once per episode, after EMAIL_DELAY seconds of drowsiness
                if not email_sent_episode and closed_time >= config.EMAIL_DELAY:
                    email_sent_episode = True
                    last_email_time    = time.time()
                    # Email is sent synchronously; UI will freeze briefly.
                    # For production, move this to a background thread.
                    send_email_alert(config.GPS_LATITUDE, config.GPS_LONGITUDE)
            else:
                # Eyes closed but threshold not reached yet
                alert_text = "NORMAL"

        else:
            # ── Eyes OPEN this frame ───────────────────────────────────────────
            eye_status         = "OPEN"
            eyes_closed_start  = None       # reset the closed-eye timer
            closed_time        = 0.0

            stop_alarm()                    # silence alarm once eyes reopen
            drowsy_alert_active = False
            email_sent_episode  = False     # reset so next episode sends a new email
            alert_text          = "NORMAL"

    else:
        # ── No face detected ───────────────────────────────────────────────────
        eyes_closed_start = None           # don't keep counting while face gone
        closed_time       = 0.0
        stop_alarm()
        drowsy_alert_active = False

    # ── 6. Choose HUD colours based on current status ─────────────────────────
    if drowsy_alert_active:
        hud_color = (0, 0, 255)          # red
    elif eye_status == "CLOSED":
        hud_color = (0, 165, 255)        # orange
    elif eye_status == "OPEN":
        hud_color = (0, 255, 0)          # green
    else:
        hud_color = (128, 128, 128)      # grey – no face

    # ── 7. Drowsiness alert banner (red overlay at top of frame) ──────────────
    if drowsy_alert_active:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame_w, 65), (0, 0, 180), cv2.FILLED)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
        cv2.putText(
            frame,
            "!! DROWSINESS DETECTED  –  WAKE UP !!",
            (10, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # ── 8. HUD text overlay ────────────────────────────────────────────────────
    top = 90   # y-coordinate of first HUD line (below the alert banner)
    row = 32   # vertical spacing between lines

    draw_text(frame, "Driver Drowsiness Detection System",
              (10, top), font_scale=0.58, color=(255, 215, 0), thickness=2)

    draw_text(frame, f"Eye Status  : {eye_status}",
              (10, top + row * 1), color=hud_color)

    draw_text(frame, f"EAR         : {ear_avg:.3f}   (threshold: {config.EAR_THRESHOLD})",
              (10, top + row * 2), color=(210, 210, 210))

    draw_text(frame, f"Closed Time : {closed_time:.1f}s   (limit: {config.DROWSY_SECONDS}s)",
              (10, top + row * 3), color=(210, 210, 210))

    draw_text(frame, f"Alert       : {alert_text}",
              (10, top + row * 4), color=hud_color)

    draw_text(frame, f"FPS         : {current_fps:.1f}",
              (10, top + row * 5), color=(170, 170, 170))

    # ── 9. Show frame ──────────────────────────────────────────────────────────
    cv2.imshow("Driver Drowsiness Detection System", frame)

    # ── 10. Exit on  q  key ────────────────────────────────────────────────────
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("[INFO] 'q' pressed – shutting down.")
        break


# ══════════════════════════════════════════════════════════════════════════════
# CLEANUP  –  always executed, even on unexpected exit
# ══════════════════════════════════════════════════════════════════════════════

cap.release()
cv2.destroyAllWindows()
face_mesh.close()

if PYGAME_AVAILABLE and pygame.mixer.get_init():
    pygame.mixer.quit()

print("[INFO] All resources released. Goodbye.")
