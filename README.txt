SIGN LANGUAGE TO TEXT AND SPEECH TRANSLATOR - run order (Ubuntu 24.04, Python 3.12)
All recordings are made by ONE person (the researcher). "Session" = one separate recording sitting.

0. bash setup.sh ; source venv/bin/activate         (installs libraries, downloads the model, writes results/environment.txt)
1. python check_camera.py                           (camera + MediaPipe test, press Q)
2. python collect_data.py --session 1 --sequences 20     (then --session 2, then --session 3; use a different day/light/clothes if possible)
3. python dataset_quality.py                        (Section 4.2 numbers)
4. python train.py --data data --holdout_session 3  (results/*.csv and *.png)
5. python realtime_app.py                           (keys: S speak, C clear, Q quit; run 2+ min for speed numbers)
   python realtime_app.py --idle_test               (2-minute idle test)
6. Fill live_tests.csv and sentence_tests.csv, then: python live_test_analysis.py
7. python report_numbers.py > results/report_numbers.txt     (every value for the report, in report order)

Old data recorded with the removed mp.solutions API must NOT be mixed with new data: delete the old data/ and model/ folders and record again.
