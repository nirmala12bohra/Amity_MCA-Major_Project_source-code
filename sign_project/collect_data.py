"""collect_data.py - record gesture sequences from the webcam.

Usage:  python collect_data.py --session 1 --sequences 20
Each sequence is 30 frames of 227 landmark features saved as a .npy file:
    data/<sign>/session<session>_<n>.npy
One person (the researcher) records all sessions. A "session" = one separate sitting
(change the day / lighting / clothes / camera position between sessions if you can).
If you run it again for the same session it continues numbering, it never overwrites.
Keys: Q = quit.
"""
import argparse, glob, os, time
import cv2, numpy as np
from common import SIGNS, SEQ_LEN, Tracker, draw_hands, extract_keypoints


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, required=True, help="1, 2 or 3")
    ap.add_argument("--sequences", type=int, default=20, help="sequences per sign in this session")
    ap.add_argument("--signs", nargs="*", default=SIGNS)
    ap.add_argument("--out", default="data")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    with Tracker() as tracker:
        for sign in args.signs:
            os.makedirs(os.path.join(args.out, sign), exist_ok=True)
            have = len(glob.glob(os.path.join(args.out, sign, f"session{args.session}_*.npy")))
            for n in range(have, args.sequences):
                # short countdown so the signer can get ready
                t0 = time.time()
                while time.time() - t0 < 2.0:
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    frame = cv2.flip(frame, 1)
                    cv2.putText(frame, f"GET READY: {sign}  ({n + 1}/{args.sequences})",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                    cv2.imshow("Collect", frame)
                    cv2.waitKey(1)
                seq = []
                while len(seq) < SEQ_LEN:
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    frame = cv2.flip(frame, 1)
                    result = tracker.process(frame)
                    seq.append(extract_keypoints(result))
                    draw_hands(frame, result)
                    cv2.putText(frame, f"RECORDING: {sign}  {len(seq)}/{SEQ_LEN}",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    cv2.imshow("Collect", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        cap.release(); cv2.destroyAllWindows(); return
                np.save(os.path.join(args.out, sign, f"session{args.session}_{n}.npy"), np.array(seq))
    cap.release()
    cv2.destroyAllWindows()
    print("Session", args.session, "finished.")


if __name__ == "__main__":
    main()
