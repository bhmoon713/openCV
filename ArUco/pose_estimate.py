#!/usr/bin/env python3
import numpy as np
import cv2
import time
import math

# ---------- Config ----------
ARUCO_TYPE = cv2.aruco.DICT_4X4_50
TARGET_ID = 1                  # <-- change if you need a different ID
MARKER_LENGTH_M = 0.02         # physical side length of the marker in METERS

# Camera intrinsics (fx, 0, cx; 0, fy, cy; 0,0,1)
K = np.array([[933.15867,    0.0,     657.59   ],
              [   0.0,     933.1586,  400.36993],
              [   0.0,       0.0,       1.0    ]], dtype=np.float64)

# Distortion (k1, k2, p1, p2[, k3]) — your values have 4 terms (k3=0)
D = np.array([-0.43948, 0.18514, 0.0, 0.0, 0.0], dtype=np.float64)

# ---------- Helpers ----------
def rvec_to_euler_zyx_deg(rvec):
    """Convert Rodrigues rvec to yaw(Z)-pitch(Y)-roll(X) in degrees."""
    R, _ = cv2.Rodrigues(rvec)
    # Z-Y-X (yaw-pitch-roll)
    sy = math.sqrt(R[0,0]**2 + R[1,0]**2)
    singular = sy < 1e-6
    if not singular:
        yaw   = math.degrees(math.atan2(R[1,0], R[0,0]))       # Z
        pitch = math.degrees(math.atan2(-R[2,0], sy))          # Y
        roll  = math.degrees(math.atan2(R[2,1], R[2,2]))       # X
    else:
        # Gimbal lock
        yaw   = math.degrees(math.atan2(-R[0,1], R[1,1]))
        pitch = math.degrees(math.atan2(-R[2,0], sy))
        roll  = 0.0
    return yaw, pitch, roll

# ---------- Setup ----------
dictionary = cv2.aruco.Dictionary_get(ARUCO_TYPE)
parameters = cv2.aruco.DetectorParameters_create()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

prev = time.time()
fps_avg = 0.0
frames = 0

print("Press 'q' to quit.")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = cv2.aruco.detectMarkers(
        gray, dictionary, parameters=parameters, cameraMatrix=K, distCoeff=D
    )

    if ids is not None and len(ids) > 0:
        # Draw all detections (boxes + IDs)
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        # Estimate pose for all detected markers at once
        rvecs, tvecs, _obj = cv2.aruco.estimatePoseSingleMarkers(
            corners, MARKER_LENGTH_M, K, D
        )

        # Find the target marker and draw/print its pose
        ids = ids.flatten()
        for i, marker_id in enumerate(ids):
            if marker_id == TARGET_ID:
                rvec = rvecs[i].reshape(3)
                tvec = tvecs[i].reshape(3)

                # Draw axis (only for the target marker)
                cv2.aruco.drawAxis(frame, K, D, rvec, tvec, MARKER_LENGTH_M * 0.5)

                yaw, pitch, roll = rvec_to_euler_zyx_deg(rvec)
                # Pretty print pose
                print(
                    "[ID {}] tvec (m): x={:+.3f}, y={:+.3f}, z={:+.3f} | "
                    "rvec: [{:+.3f}, {:+.3f}, {:+.3f}] | "
                    "Yaw/Pitch/Roll (deg): [{:+.1f}, {:+.1f}, {:+.1f}]".format(
                        marker_id, tvec[0], tvec[1], tvec[2],
                        rvec[0], rvec[1], rvec[2],
                        yaw, pitch, roll
                    )
                )

                # Annotate on image
                c = corners[i].reshape(4,2).mean(axis=0).astype(int)
                cv2.putText(frame,
                            "ID {}  x={:.2f} y={:.2f} z={:.2f} m".format(marker_id, tvec[0], tvec[1], tvec[2]),
                            (c[0]-60, c[1]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                break  # stop after handling the target ID

    # FPS (optional)
    frames += 1
    now = time.time()
    if now - prev >= 0.5:
        fps = frames / (now - prev)
        fps_avg = 0.9*fps_avg + 0.1*fps if fps_avg > 0 else fps
        prev, frames = now, 0
    cv2.putText(frame, "FPS: {:.1f}".format(fps_avg), (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.imshow("ArUco Pose (ID={})".format(TARGET_ID), frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
