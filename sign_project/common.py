"""common.py - shared settings, MediaPipe Holistic Landmarker wrapper and landmark feature extraction.

Uses the current MediaPipe Tasks API (mp.tasks.vision.HolisticLandmarker). The old
mp.solutions.holistic API was removed from MediaPipe in version 0.10.31.
"""
import os, time
import cv2
import numpy as np
import mediapipe as mp

SIGNS = ["hello", "thank_you", "please", "sorry", "yes", "no", "help",
         "water", "food", "doctor", "medicine", "emergency", "I", "you",
         "want", "need", "where", "toilet", "good", "bye"]
SEQ_LEN = 30            # frames per gesture window
N_FEATURES = 227        # 63 + 63 + 21 + 80
MODEL_PATH = os.path.join("models", "holistic_landmarker.task")

# Pose landmarks used: nose, shoulders, elbows, wrists
POSE_IDX = [0, 11, 12, 13, 14, 15, 16]
# 40 face-mesh points: outer lips, eyebrows, eye corners/lids, nose tip, chin
FACE_IDX = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39,
            37, 0, 267, 269, 270, 409,
            70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
            33, 133, 159, 145, 362, 263, 386, 374,
            1, 152]

HAND_CONNECTIONS = [(c.start, c.end) for c in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS]


class Tracker:
    """Wraps HolisticLandmarker in VIDEO mode. Use:  with Tracker() as t:  result = t.process(frame_bgr)"""

    def __init__(self, model_path=MODEL_PATH, min_conf=0.5):
        if not os.path.exists(model_path):
            raise SystemExit("Model file %s not found. Run:  python download_model.py" % model_path)
        opts = mp.tasks.vision.HolisticLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            min_face_detection_confidence=min_conf,
            min_pose_detection_confidence=min_conf,
            min_hand_landmarks_confidence=min_conf)
        self._lm = mp.tasks.vision.HolisticLandmarker.create_from_options(opts)
        self._last_ts = -1

    def process(self, frame_bgr):
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int(time.monotonic() * 1000)
        ts = max(ts, self._last_ts + 1)          # timestamps must strictly increase
        self._last_ts = ts
        return self._lm.detect_for_video(image, ts)

    def close(self):
        self._lm.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def hands_visible(result):
    return bool(result.left_hand_landmarks) or bool(result.right_hand_landmarks)


def draw_hands(frame, result):
    """Draw both hands (replacement for the removed mp.solutions.drawing_utils)."""
    h, w = frame.shape[:2]
    for lms in (result.left_hand_landmarks, result.right_hand_landmarks):
        if not lms:
            continue
        pts = [(int(p.x * w), int(p.y * h)) for p in lms]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 200, 0), 2)
        for p in pts:
            cv2.circle(frame, p, 3, (0, 0, 255), -1)


def _to_array(landmarks, idx=None, dims=3):
    sel = range(len(landmarks)) if idx is None else idx
    return np.array([[landmarks[i].x, landmarks[i].y, landmarks[i].z][:dims] for i in sel],
                    dtype=np.float32)


def extract_keypoints(result):
    """Turn one HolisticLandmarker result into a 227-value feature vector.

    Everything is expressed relative to the mid-point between the shoulders
    and divided by the shoulder width, so the features do not change when the
    signer moves closer to or further from the camera. Missing parts are
    filled with zeros (the model learns to treat zeros as 'not visible').
    """
    if not result.pose_landmarks:
        return np.zeros(N_FEATURES, dtype=np.float32)

    pose = _to_array(result.pose_landmarks, POSE_IDX)
    anchor = (pose[1] + pose[2]) / 2.0                 # shoulder mid-point
    scale = np.linalg.norm(pose[1][:2] - pose[2][:2]) + 1e-6

    def norm(arr):
        return (arr - anchor) / scale

    def hand(lms):
        if not lms:
            return np.zeros(63, dtype=np.float32)
        return norm(_to_array(lms)).flatten()

    if not result.face_landmarks:
        face = np.zeros(80, dtype=np.float32)
    else:
        face = norm(_to_array(result.face_landmarks, FACE_IDX))[:, :2].flatten()

    vec = np.concatenate([hand(result.left_hand_landmarks),
                          hand(result.right_hand_landmarks),
                          norm(pose).flatten(),
                          face]).astype(np.float32)
    assert vec.shape[0] == N_FEATURES
    return vec
