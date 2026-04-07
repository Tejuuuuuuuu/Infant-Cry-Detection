import numpy as np
import librosa
from tensorflow.keras.models import load_model
import joblib

# Load model and encoder
model = load_model('infant_cry_cnn_model.h5')
encoder = joblib.load('label_encoder.pkl')

# Parameters
max_len = 100
n_mfcc = 40

def predict_cry(audio_path):
    try:
        audio, sr = librosa.load(audio_path, sr=22050)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        # Pad or truncate
        if mfcc.shape[1] < max_len:
            mfcc = np.pad(mfcc, ((0, 0), (0, max_len - mfcc.shape[1])), mode='constant')
        else:
            mfcc = mfcc[:, :max_len]
        # Reshape
        mfcc = mfcc[np.newaxis, ..., np.newaxis]
        # Predict
        prediction = model.predict(mfcc)
        predicted_class = np.argmax(prediction, axis=1)
        predicted_label = encoder.inverse_transform(predicted_class)[0]
        confidence = np.max(prediction)
        return predicted_label, confidence
    except Exception as e:
        return f"Error: {e}", 0

if __name__ == "__main__":
    # Test with a file
    result, conf = predict_cry('test.wav')
    print(f"Predicted: {result}, Confidence: {conf:.2f}")