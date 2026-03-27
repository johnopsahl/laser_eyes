import time

import cv2
import mediapipe as mp
import numpy as np

# ── MediaPipe setup ────────────────────────────────────────────────────────────
mp_face_mesh = mp.solutions.face_mesh
mp_drawing   = mp.solutions.drawing_utils
mp_styles    = mp.solutions.drawing_styles

# Specific landmark indices used for PnP solving
# (nose tip, chin, left eye corner, right eye corner, left mouth, right mouth)
POSE_LANDMARKS = [1, 152, 263, 33, 287, 57]

# Iris centres (available when refine_landmarks=True)
LEFT_IRIS_CENTER  = 468
RIGHT_IRIS_CENTER = 473

# Eye corners used to compute eye-centre and eye-width for normalisation
# Right eye: outer=33, inner=133  |  Left eye: inner=362, outer=263
RIGHT_EYE_CORNERS = (33,  133)
LEFT_EYE_CORNERS  = (362, 263)
# Eye top/bottom for vertical span
RIGHT_EYE_TB = (159, 145)
LEFT_EYE_TB  = (386, 374)

# 6-point MAR landmarks (left-corner, right-corner, top1, bot1, top2, bot2)
# MAR = (||top1-bot1|| + ||top2-bot2||) / (2 * ||left-right||)
MOUTH_MAR_PTS       = (61, 291, 82, 312, 87, 317)
MOUTH_OPEN_THRESH   = 0.25  # MAR above this → mouth considered open
MOUTH_CLOSE_DELAY   = 0.75  # seconds mouth must stay closed before lasers turn off
MOUTH_REOPEN_DELAY  = 0.3   # seconds mouth must stay open before lasers reactivate

# Set True to hide all diagnostics (mesh, axes, HUD, pupils) and show only lasers
LASERS_ONLY = True

# Canonical 3-D face model coordinates (metres, centred at nose tip)
MODEL_POINTS = np.array([
    [ 0.0000,  0.0000,  0.0000],   # Nose tip
    [ 0.0000, -0.0636, -0.0238],   # Chin
    [-0.0457, -0.0200, -0.0290],   # Left eye left corner
    [ 0.0457, -0.0200, -0.0290],   # Right eye right corner
    [-0.0275, -0.0350, -0.0395],   # Left mouth corner
    [ 0.0275, -0.0350, -0.0395],   # Right mouth corner
], dtype=np.float64)

# Axis length for the drawn orientation arrow (in same units as model)
AXIS_LENGTH = 0.05


def build_camera_matrix(w: int, h: int) -> np.ndarray:
    """Approximate camera intrinsics from frame size."""
    focal = w  # reasonable approximation: focal ≈ image width
    cx, cy = w / 2.0, h / 2.0
    return np.array([
        [focal,   0,    cx],
        [  0,   focal,  cy],
        [  0,     0,     1],
    ], dtype=np.float64)


def rotation_matrix_to_euler(R: np.ndarray):
    """Convert a 3×3 rotation matrix to (pitch, yaw, roll) in degrees."""
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        pitch = np.degrees(np.arctan2( R[2, 1],  R[2, 2]))
        yaw   = np.degrees(np.arctan2(-R[2, 0],  sy))
        roll  = np.degrees(np.arctan2( R[1, 0],  R[0, 0]))
    else:
        pitch = np.degrees(np.arctan2(-R[1, 2],  R[1, 1]))
        yaw   = np.degrees(np.arctan2(-R[2, 0],  sy))
        roll  = 0.0
    return pitch, yaw, roll


def direction_label(yaw: float, pitch: float) -> str:
    """Convert yaw/pitch angles to a human-readable gaze direction."""
    parts = []
    if   pitch < -15: parts.append("UP")
    elif pitch >  15: parts.append("DOWN")
    if   yaw   < -20: parts.append("LEFT")
    elif yaw   >  20: parts.append("RIGHT")
    return " ".join(parts) if parts else "FORWARD"


def draw_axes(frame, rotation_vec, translation_vec, camera_matrix, dist_coeffs,
              nose_2d, length=AXIS_LENGTH):
    """Project 3-D axis endpoints and draw coloured arrows from nose tip."""
    axis_3d = np.float32([
        [length, 0,      0     ],   # X  → red   (right)
        [0,      length, 0     ],   # Y  → green (down in CV coords)
        [0,      0,      length],   # Z  → blue  (toward camera / forward)
    ])
    pts, _ = cv2.projectPoints(axis_3d, rotation_vec, translation_vec,
                               camera_matrix, dist_coeffs)
    pts = pts.reshape(-1, 2).astype(int)
    o   = tuple(nose_2d.astype(int))

    cv2.arrowedLine(frame, o, tuple(pts[0]), (0,   0,   255), 3, tipLength=0.2)  # X red
    cv2.arrowedLine(frame, o, tuple(pts[1]), (0,   255, 0  ), 3, tipLength=0.2)  # Y green
    cv2.arrowedLine(frame, o, tuple(pts[2]), (255, 0,   0  ), 3, tipLength=0.2)  # Z blue


def mouth_mar(lms, pts, w: int, h: int) -> float:
    """Compute the Mouth Aspect Ratio (opening height / width)."""
    def pt(i):
        return np.array([lms[i].x * w, lms[i].y * h])
    lc, rc, t1, b1, t2, b2 = pts
    horiz = np.linalg.norm(pt(lc) - pt(rc))
    if horiz < 1e-6:
        return 0.0
    return (np.linalg.norm(pt(t1) - pt(b1)) + np.linalg.norm(pt(t2) - pt(b2))) / (2.0 * horiz)


def draw_pupils(frame, lms, w: int, h: int, draw: bool = True):
    """
    Draw iris circles and compute normalised pupil offset for each eye.

    Returns (left_offset, right_offset) as (dx, dy) tuples in [-1, 1] where
    positive-x = pupil shifted toward the nose, positive-y = pupil shifted down.
    Pass draw=False to skip rendering and only compute positions/offsets.
    """
    def iris_info(iris_idx, corner_a, corner_b, top_idx, bot_idx):
        iris  = np.array([lms[iris_idx].x * w, lms[iris_idx].y * h])
        ca    = np.array([lms[corner_a].x * w,  lms[corner_a].y * h])
        cb    = np.array([lms[corner_b].x * w,  lms[corner_b].y * h])
        top   = np.array([lms[top_idx].x * w,   lms[top_idx].y * h])
        bot   = np.array([lms[bot_idx].x * w,   lms[bot_idx].y * h])
        eye_w = np.linalg.norm(ca - cb)
        eye_h = np.linalg.norm(top - bot)
        center = (ca + cb) / 2.0
        radius = int(eye_w * 0.18)
        offset = iris - center
        # Normalise: +1 = fully right/down, -1 = fully left/up
        nx = np.clip(offset[0] / (eye_w * 0.35 + 1e-6), -1.0, 1.0)
        ny = np.clip(offset[1] / (eye_h * 0.35 + 1e-6), -1.0, 1.0)
        return iris.astype(int), radius, (nx, ny)

    l_pos, l_r, l_off = iris_info(
        LEFT_IRIS_CENTER,  *LEFT_EYE_CORNERS,  *LEFT_EYE_TB)
    r_pos, r_r, r_off = iris_info(
        RIGHT_IRIS_CENTER, *RIGHT_EYE_CORNERS, *RIGHT_EYE_TB)

    if draw:
        # Outer glow ring
        cv2.circle(frame, tuple(l_pos), l_r + 3, (0,  180, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, tuple(r_pos), r_r + 3, (0,  180, 255), 2, cv2.LINE_AA)
        # Filled iris disc
        cv2.circle(frame, tuple(l_pos), l_r,     (0,  120, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(r_pos), r_r,     (0,  120, 255), -1, cv2.LINE_AA)
        # Pupil dot
        cv2.circle(frame, tuple(l_pos), max(1, l_r // 3), (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(r_pos), max(1, r_r // 3), (0, 0, 0), -1, cv2.LINE_AA)

    return l_pos, r_pos, l_off, r_off


def draw_lasers(frame, l_pos, r_pos, nose_2d,
                rotation_vec, translation_vec, camera_matrix, dist_coeffs,
                left_on: bool = True, right_on: bool = True):
    """
    Fire laser beams from each iris centre along the head-pose gaze direction.

    The gaze direction is derived by projecting a point 0.3 m ahead of the nose
    along the face model's forward (+Z) axis and computing the resulting 2-D vector.
    Per-eye on/off flags suppress the beam when an eye has been closed too long.
    """
    if not left_on and not right_on:
        return

    h, w = frame.shape[:2]

    # A point directly in front of the nose in face-model space (+Z = forward)
    forward_3d = np.array([[0.0, 0.0, 0.3]], dtype=np.float64)
    fwd_2d, _ = cv2.projectPoints(
        forward_3d, rotation_vec, translation_vec, camera_matrix, dist_coeffs)
    fwd_2d = fwd_2d.reshape(2)

    # 2-D gaze direction (from nose tip toward the projected forward point)
    gaze = fwd_2d - nose_2d
    gaze_len = np.hypot(gaze[0], gaze[1])
    if gaze_len < 1:
        return
    gaze = gaze / gaze_len  # unit vector

    beam_reach = max(w, h) * 2   # long enough to always exit the frame

    for pos, enabled in ((l_pos, left_on), (r_pos, right_on)):
        if not enabled:
            continue
        ox, oy = int(pos[0]), int(pos[1])
        ex = int(ox + gaze[0] * beam_reach)
        ey = int(oy + gaze[1] * beam_reach)

        # Wide, dim glow layer
        glow = frame.copy()
        cv2.line(glow, (ox, oy), (ex, ey), (0, 0, 255), thickness=14)
        cv2.addWeighted(glow, 0.35, frame, 0.65, 0, frame)

        # Narrow mid-glow
        cv2.line(frame, (ox, oy), (ex, ey), (60, 0, 220), thickness=5)

        # Bright white core
        cv2.line(frame, (ox, oy), (ex, ey), (255, 255, 255), thickness=1)


def draw_hud(frame, pitch, yaw, roll, direction, left_off=None, right_off=None):
    """Overlay angle readouts and direction label."""
    h, w = frame.shape[:2]

    panel_bottom = 130 if (left_off is None) else 195
    # Semi-transparent background panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (310, panel_bottom), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    font  = cv2.FONT_HERSHEY_SIMPLEX
    color = (220, 220, 220)
    cv2.putText(frame, f"Pitch : {pitch:+.1f} deg", (20,  40), font, 0.65, color, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Yaw   : {yaw:+.1f} deg",   (20,  65), font, 0.65, color, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Roll  : {roll:+.1f} deg",  (20,  90), font, 0.65, color, 1, cv2.LINE_AA)

    # Direction badge
    badge_color = (0, 200, 80) if direction == "FORWARD" else (0, 140, 255)
    cv2.putText(frame, direction, (20, 120), font, 0.80, badge_color, 2, cv2.LINE_AA)

    # Pupil offset readouts
    if left_off is not None and right_off is not None:
        lx, ly = left_off
        rx, ry = right_off
        pupil_color = (0, 180, 255)
        cv2.putText(frame, f"L pupil x:{lx:+.2f} y:{ly:+.2f}",
                    (20, 150), font, 0.55, pupil_color, 1, cv2.LINE_AA)
        cv2.putText(frame, f"R pupil x:{rx:+.2f} y:{ry:+.2f}",
                    (20, 175), font, 0.55, pupil_color, 1, cv2.LINE_AA)

    # Axis legend (bottom-left)
    cv2.putText(frame, "X=red  Y=green  Z=blue", (10, h - 12),
                font, 0.45, (160, 160, 160), 1, cv2.LINE_AA)
    cv2.putText(frame, "Press Q to quit", (w - 175, h - 12),
                font, 0.45, (160, 160, 160), 1, cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam (index 0).")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    dist_coeffs = np.zeros((4, 1), dtype=np.float64)  # assume no lens distortion

    # Mouth tracking
    mouth_closed_since: float | None = None
    mouth_open_since:   float | None = None

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:

        cv2.namedWindow("Head Pose Estimation", cv2.WINDOW_NORMAL)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]
            camera_matrix = build_camera_matrix(w, h)

            # MediaPipe expects RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = face_mesh.process(rgb)
            rgb.flags.writeable = True

            if results.multi_face_landmarks:
                lms = results.multi_face_landmarks[0].landmark

                # Draw the full mesh (subtle, for reference)
                if not LASERS_ONLY:
                    mp_drawing.draw_landmarks(
                        frame,
                        results.multi_face_landmarks[0],
                        mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style(),
                    )

                # Collect 2-D image points for the 6 pose landmarks
                image_points = np.array([
                    [lms[i].x * w, lms[i].y * h] for i in POSE_LANDMARKS
                ], dtype=np.float64)

                nose_2d = image_points[0]   # nose tip in image space

                # Solve PnP
                success, rotation_vec, translation_vec = cv2.solvePnP(
                    MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )

                # Pupil tracking (iris landmarks from refine_landmarks=True)
                l_pos, r_pos, left_off, right_off = draw_pupils(
                    frame, lms, w, h, draw=not LASERS_ONLY)

                # ── Mouth open/closed tracking ────────────────────────────
                now = time.monotonic()
                mar = mouth_mar(lms, MOUTH_MAR_PTS, w, h)

                if mar < MOUTH_OPEN_THRESH:
                    if mouth_closed_since is None:
                        mouth_closed_since = now
                    mouth_open_since = None
                else:
                    if mouth_open_since is None:
                        mouth_open_since = now
                    mouth_closed_since = None

                mouth_suppressed = (
                    mouth_closed_since is not None and
                    now - mouth_closed_since >= MOUTH_CLOSE_DELAY
                )
                mouth_ready = (
                    mouth_open_since is not None and
                    now - mouth_open_since >= MOUTH_REOPEN_DELAY
                )
                # ──────────────────────────────────────────────────────────

                # Lasers on only when mouth is open long enough to reactivate
                lasers_on = not mouth_suppressed and mouth_ready
                left_laser_on  = lasers_on
                right_laser_on = lasers_on
                # ──────────────────────────────────────────────────────────

                if success:
                    # Convert rotation vector → matrix → Euler angles
                    R, _ = cv2.Rodrigues(rotation_vec)
                    pitch, yaw, roll = rotation_matrix_to_euler(R)

                    direction = direction_label(yaw, pitch)

                    draw_lasers(frame, l_pos, r_pos, nose_2d,
                                rotation_vec, translation_vec,
                                camera_matrix, dist_coeffs,
                                left_on=left_laser_on, right_on=right_laser_on)
                    if not LASERS_ONLY:
                        draw_axes(frame, rotation_vec, translation_vec,
                                  camera_matrix, dist_coeffs, nose_2d)
                        draw_hud(frame, pitch, yaw, roll, direction, left_off, right_off)

            else:
                if not LASERS_ONLY:
                    cv2.putText(frame, "No face detected", (20, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 80, 255), 2, cv2.LINE_AA)

            cv2.imshow("Head Pose Estimation", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()