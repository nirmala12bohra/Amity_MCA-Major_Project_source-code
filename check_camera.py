"""check_camera.py - quick test that webcam + MediaPipe work. Press Q to quit.
Usage: python check_camera.py [--camera 0]
"""
import argparse
import cv2
from common import Tracker, draw_hands, hands_visible, extract_keypoints

ap = argparse.ArgumentParser()
ap.add_argument("--camera", type=int, default=0)
args = ap.parse_args()

cap = cv2.VideoCapture(args.camera)
print("Camera opened:", cap.isOpened())
with Tracker() as tracker:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        r = tracker.process(frame)
        k = extract_keypoints(r)
        draw_hands(frame, r)
        cv2.putText(frame, f"pose:{bool(r.pose_landmarks)} hands:{hands_visible(r)} features:{k.shape[0]}",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Check", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
cap.release()
cv2.destroyAllWindows()
