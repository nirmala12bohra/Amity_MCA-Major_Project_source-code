"""realtime_app.py - live sign-to-text and sign-to-speech translator.

Keys:  S = speak the current sentence   C = clear sentence   Q = quit
Options:
  --idle_test   run the 2-minute idle test (sit still, do not sign) and count false words
On exit it saves average speed numbers to results/realtime_timing.csv (for Table 11).
"""
import argparse, collections, os, queue, threading, time
import cv2, numpy as np
import keras
import pyttsx3
import pandas as pd
from common import SIGNS, SEQ_LEN, Tracker, draw_hands, hands_visible, extract_keypoints

CONF_THRESHOLD = 0.85     # minimum softmax probability to accept a sign
VOTE_WINDOW = 8           # recent predictions considered
VOTE_NEEDED = 6           # how many of them must agree
COOLDOWN = 1.2            # seconds before the same sign can be added again
PAUSE_TO_SPEAK = 2.5      # seconds without hands before auto-speaking
IDLE_SECONDS = 120


class Speaker(threading.Thread):
    """Runs text-to-speech in the background so video never freezes."""
    def __init__(self):
        super().__init__(daemon=True)
        self.q = queue.Queue()
        self.start()

    def run(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", 165)
        while True:
            text = self.q.get()
            engine.say(text)
            engine.runAndWait()

    def say(self, text):
        self.q.put(text)


def to_sentence(words):
    """Very small rule-based gloss-to-sentence step."""
    if not words:
        return ""
    text = " ".join(w.replace("_", " ") for w in words)
    text = text[0].upper() + text[1:]
    if words[0] in ("where",):
        return text + "?"
    return text + "."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--idle_test", action="store_true")
    args = ap.parse_args()

    model = keras.models.load_model("model/lstm_sign.keras")
    model.predict_on_batch(np.zeros((1, SEQ_LEN, 227), dtype=np.float32))   # warm-up (compiles the graph once)
    speaker = Speaker()
    buffer = collections.deque(maxlen=SEQ_LEN)
    votes = collections.deque(maxlen=VOTE_WINDOW)
    words, last_word, last_time = [], None, 0.0
    last_hand_time, spoken = time.time(), True
    fps_t, fps = time.time(), 0.0
    t_mp, t_lstm, fps_log = [], [], []
    start = time.time()

    cap = cv2.VideoCapture(args.camera)
    with Tracker() as tracker:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            t0 = time.perf_counter()
            results = tracker.process(frame)
            t_mp.append((time.perf_counter() - t0) * 1000)
            buffer.append(extract_keypoints(results))
            visible = hands_visible(results)
            now = time.time()
            if visible:
                last_hand_time, spoken = now, False

            label, prob = "", 0.0
            if len(buffer) == SEQ_LEN and visible:
                t0 = time.perf_counter()
                # predict_on_batch is ~20x faster than model.predict() for one window at a time
                probs = np.asarray(model.predict_on_batch(np.expand_dims(np.array(buffer), 0)))[0]
                t_lstm.append((time.perf_counter() - t0) * 1000)
                idx = int(probs.argmax()); prob = float(probs[idx])
                votes.append(idx if prob >= CONF_THRESHOLD else -1)
                top, count = collections.Counter(votes).most_common(1)[0]
                if top != -1 and count >= VOTE_NEEDED:
                    label = SIGNS[top]
                    if label != last_word or now - last_time > COOLDOWN:
                        words.append(label); last_word, last_time = label, now
                        votes.clear()
            elif not visible:
                votes.clear()

            # speak automatically after a pause (not during the idle test)
            if (not args.idle_test) and words and not spoken and now - last_hand_time > PAUSE_TO_SPEAK:
                speaker.say(to_sentence(words)); spoken = True

            # on-screen captions
            draw_hands(frame, results)
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, h - 60), (w, h), (0, 0, 0), -1)
            cv2.putText(frame, to_sentence(words), (15, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            fps = 0.9 * fps + 0.1 / max(now - fps_t, 1e-6); fps_t = now
            fps_log.append(fps)
            top_line = f"{label} {prob:.2f}  FPS {fps:.0f}"
            if args.idle_test:
                top_line += f"  IDLE {int(now - start)}/{IDLE_SECONDS}s  false words: {len(words)}"
            cv2.putText(frame, top_line, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Sign Language Translator", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                words.clear()
            elif key == ord("s") and words:
                speaker.say(to_sentence(words)); spoken = True
            if args.idle_test and now - start >= IDLE_SECONDS:
                break
    cap.release()
    cv2.destroyAllWindows()

    os.makedirs("results", exist_ok=True)
    if fps_log[30:] and not args.idle_test:     # ignore the first frames (warm-up)
        pd.DataFrame([[np.mean(fps_log[30:]), np.mean(t_mp[30:]), np.mean(t_lstm) if t_lstm else np.nan]],
                     columns=["avg_fps", "mediapipe_ms_per_frame", "lstm_ms_per_window"]
                     ).round(2).to_csv("results/realtime_timing.csv", index=False)
        print("Saved results/realtime_timing.csv")
    if args.idle_test:
        pd.DataFrame([[len(words)]], columns=["false_words_in_2_min"]).to_csv(
            "results/idle_test.csv", index=False)
        print("Idle test: %d false words in %d s" % (len(words), IDLE_SECONDS))


if __name__ == "__main__":
    main()
