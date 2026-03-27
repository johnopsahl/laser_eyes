import cv2
import numpy as np

# Load classifiers
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


def draw_laser(frame, origin, direction, color=(0, 0, 255)):
    """Draw a glowing laser beam from origin in the given direction to the frame edge."""
    h, w = frame.shape[:2]
    ox, oy = origin
    dx, dy = direction

    length = np.hypot(dx, dy)
    if length < 1:
        return

    # Normalise and scale to reach beyond the frame boundary
    scale = max(w, h) * 2
    ex = int(ox + dx / length * scale)
    ey = int(oy + dy / length * scale)

    # Glow layer: wide, dim line blended onto a separate image
    glow = frame.copy()
    cv2.line(glow, (ox, oy), (ex, ey), color, thickness=12)
    cv2.addWeighted(glow, 0.4, frame, 0.6, 0, frame)

    # Core beam: thin, bright line
    cv2.line(frame, (ox, oy), (ex, ey), (255, 255, 255), thickness=2)


cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(roi_gray)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

            # Detect pupil within the eye ROI
            pupil_roi = roi_gray[ey:ey+eh, ex:ex+ew]
            _, thresh = cv2.threshold(pupil_roi, 50, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue

            largest = max(contours, key=cv2.contourArea)
            (px, py, pw, ph) = cv2.boundingRect(largest)

            # Pupil centre in frame coordinates
            pupil_cx = x + ex + px + pw / 2
            pupil_cy = y + ey + py + ph / 2

            # Eye centre in frame coordinates
            eye_cx = x + ex + ew / 2
            eye_cy = y + ey + eh / 2

            cv2.circle(frame, (int(pupil_cx), int(pupil_cy)), 3, (255, 0, 0), -1)

            # Gaze vector: direction pupil is displaced from eye centre
            gaze_dx = pupil_cx - eye_cx
            gaze_dy = pupil_cy - eye_cy

            draw_laser(
                frame,
                origin=(int(pupil_cx), int(pupil_cy)),
                direction=(gaze_dx, gaze_dy),
                color=(0, 0, 255),
            )

    cv2.imshow('Laser Eyes', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()