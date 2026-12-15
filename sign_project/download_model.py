"""download_model.py - download the MediaPipe Holistic Landmarker model bundle (one time).

The new MediaPipe Tasks API needs a model file; the old mp.solutions.holistic bundled it.
If this download fails, get "holistic_landmarker.task" from the Models section of the official
page https://ai.google.dev/edge/mediapipe/solutions/vision/holistic_landmarker and put it in models/.
"""
import os, urllib.request
from common import MODEL_PATH

URL = ("https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
       "holistic_landmarker/float16/latest/holistic_landmarker.task")

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
    print("Model already present:", MODEL_PATH)
else:
    print("Downloading", URL)
    urllib.request.urlretrieve(URL, MODEL_PATH)
    size = os.path.getsize(MODEL_PATH)
    if size < 1_000_000:
        os.remove(MODEL_PATH)
        raise SystemExit("Download looks wrong (file too small). Download the model manually, see top of this file.")
    print("Saved %s (%.1f MB)" % (MODEL_PATH, size / 1e6))
