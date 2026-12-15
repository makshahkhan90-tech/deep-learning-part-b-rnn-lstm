# RNN vs LSTM - Sentiment Classification

Shah Khan Aslam (F25-016) | Superior University

Self-collected dataset: 560 rows (277 Positive, 283 Negative)
Same split for both: Train 392 / Val 84 / Test 84

## Results
- RNN: 67.86% Accuracy, F1 0.6494
- LSTM: 78.57% Accuracy, F1 0.7857

## Run
py Generate-Dataset.py
py -m pip install torch scikit-learn matplotlib
py Train.py

## Demo
https://deep-learning-part-b-rnn-lstm.vercel.app/
