#!/usr/bin/env python3
import numpy as np
import cv2
import math, time

# ---------- CONFIG ----------
ARUCO_TYPE = cv2.aruco.DICT_4X4_50
TARGET_ID = 1                   # Marker ID you want to track
MARKER_LENGTH_M = 0.016          # Marker side length in meters (e.g. 2 cm)

# Logitech C922 approximate intrinsics @1280×720
K = np.array([
    [925.0,   0.0, 640.0],
    [  0.0, 925.0, 360.0],
    [  0.0,   0.0,   1.0]
], dtype=np.float64)

D = np.array([-0.042, 0.016, 0.0008, -0.0015, 0.0], dtype=np.float64)

# ---------- HELPERS ----------
def rvec_to_euler_zyx_deg(rvec):
    R, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(R[0,0]**2 + R[1,0]**2)
    singular = sy < 1e-6
    if not singular:
        yaw   = math.degrees(math.atan2(R[1,0], R[0,0]))   # Z
        pitch = math.degrees(math.atan2(-R[2,0], sy))      # Y
        roll  = math.degrees(math.atan2(R[2,1], R[2,2]))   # X
    else:
        yaw   = math.degrees(math.atan2(-R[0,1], R[1,1]))
        pitch = math.degrees(math.atan2(-R[2,0], sy))
        roll  = 0.0
    return yaw, pitch, roll

# ---------- DETECTOR ----------
aruco_dict = cv2.aruco.Dictionary_get(ARUCO_TYPE)
parameters = cv2.aruco.DetectorParameters_create()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Press 'q' to quit.")
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        print("Frame grab failed.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = cv2.aruco.detectMarkers(
        gray, aruco_dict, parameters=parameters, cameraMatrix=K, distCoeff=D)

    if ids is not None and len(ids) > 0:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            corners, MARKER_LENGTH_M, K, D)

        ids = ids.flatten()
        for i, marker_id in enumerate(ids):
            if marker_id == TARGET_ID:
                rvec, tvec = rvecs[i].reshape(3), tvecs[i].reshape(3)
                cv2.aruco.drawAxis(frame, K, D, rvec, tvec, MARKER_LENGTH_M*0.5)

                yaw, pitch, roll = rvec_to_euler_zyx_deg(rvec)
                print("[ID {:>2}]  x={:+.3f}  y={:+.3f}  z={:+.3f} m | "
                      "Yaw/Pitch/Roll={:+.1f}/{:+.1f}/{:+.1f} deg"
                      .format(marker_id, *tvec, yaw, pitch, roll))

                center = corners[i].reshape(4,2).mean(axis=0).astype(int)
                cv2.putText(frame,
                            f"ID{marker_id} z={tvec[2]:.2f} m",
                            (center[0]-60, center[1]-20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                break

    cv2.imshow("Logitech C922 ArUco Pose", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
