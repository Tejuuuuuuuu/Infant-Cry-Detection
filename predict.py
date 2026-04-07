import librosa
import numpy as np
import joblib

# Load trained model
model = joblib.load("baby_cry_model.pkl")

def extract_features(file_path):
    audio, sr = librosa.load(file_path, res_type='kaiser_fast')
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc_scaled = np.mean(mfcc.T, axis=0)
    return mfcc_scaled

# Test audio file
audio_file = "test2.wav"

features = extract_features(audio_file)
features = features.reshape(1, -1)

prediction = model.predict(features)
label_map = {
0: "belly_pain",
1: "burping",
2: "discomfort",
3: "hungry",
4: "tired",
5: "pain",
6: "sleepy",
7: "other"
}

prediction = model.predict(features)

print("Prediction:", label_map[prediction[0]])
