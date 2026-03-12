# ============================================================
# utils.py  —  Helper / utility functions
# ============================================================

import math
import cv2


# ── Euclidean distance ────────────────────────────────────────────────────────

def euclidean_distance(point1, point2):
    """Return the Euclidean distance between two (x, y) pixel points."""
    return math.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)


# ── Eye Aspect Ratio (EAR) ────────────────────────────────────────────────────

def calculate_ear(eye_points):
    """
    Calculate the Eye Aspect Ratio (EAR) for a single eye.

    The EAR measures how 'open' an eye is.  A low value means the eye is closed.

    eye_points must be a list of exactly 6 (x, y) tuples in this order:
        p1 – left  corner  (inner/outer horizontal extreme, left side)
        p2 – top-left      (upper eyelid, left of centre)
        p3 – top-right     (upper eyelid, right of centre)
        p4 – right corner  (inner/outer horizontal extreme, right side)
        p5 – bottom-right  (lower eyelid, right of centre)
        p6 – bottom-left   (lower eyelid, left of centre)

    Formula:
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

    Returns:
        float: EAR value (0.0 if horizontal distance is zero / degenerate)
    """
    if len(eye_points) != 6:
        return 0.0

    p1, p2, p3, p4, p5, p6 = eye_points

    # Vertical distances (outer and inner pairs)
    vertical1  = euclidean_distance(p2, p6)
    vertical2  = euclidean_distance(p3, p5)

    # Horizontal distance (width of the eye)
    horizontal = euclidean_distance(p1, p4)

    if horizontal == 0.0:
        return 0.0

    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear


# ── Google Maps link builder ──────────────────────────────────────────────────

def build_maps_link(latitude, longitude):
    """Return a Google Maps URL string for the given coordinates."""
    return f"https://www.google.com/maps?q={latitude},{longitude}"


# ── On-screen text with background ───────────────────────────────────────────

def draw_text(frame, text, position,
              font_scale=0.60, color=(0, 255, 0), thickness=2):
    """
    Draw text on a video frame with a semi-transparent dark background box,
    making it readable over any background colour.

    Parameters:
        frame      – OpenCV BGR image (numpy array), modified in-place.
        text       – String to display.
        position   – (x, y) pixel coordinate of the bottom-left of the text.
        font_scale – Font size multiplier.
        color      – BGR tuple for the text colour.
        thickness  – Stroke thickness in pixels.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = position

    # Measure text bounding box so we can draw a background rectangle
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    pad = 3
    # Draw filled dark rectangle behind the text
    cv2.rectangle(
        frame,
        (x - pad, y - text_h - pad),
        (x + text_w + pad, y + baseline + pad),
        (0, 0, 0),
        cv2.FILLED,
    )

    # Render the text on top of the rectangle
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
