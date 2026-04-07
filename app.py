import streamlit as st
import numpy as np
import librosa
from tensorflow.keras.models import load_model
import joblib
import tempfile
import os

# Load model and encoder
@st.cache_resource
def load_resources():
    model = load_model('infant_cry_cnn_model.h5')
    encoder = joblib.load('label_encoder.pkl')
    return model, encoder

model, encoder = load_resources()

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

st.title("Infant Cry Detection & Classification System")

st.markdown("""
This system analyzes infant crying sounds and classifies them into different need categories such as hunger, pain, discomfort, and sleepiness.
""")

uploaded_file = st.file_uploader("Upload an audio file (.wav)", type=['wav'])

if uploaded_file is not None:
    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    st.audio(uploaded_file, format='audio/wav')

    if st.button("Predict"):
        with st.spinner("Analyzing..."):
            result, conf = predict_cry(tmp_path)
        if "Error" not in result:
            st.success(f"Predicted Cry Type: **{result}**")
            st.info(f"Confidence: {conf:.2f}")
        else:
            st.error(result)

    # Clean up
    os.unlink(tmp_path)

st.markdown("---")
st.markdown("**Project Team:** Ms. Vidhi Deshmukh, Ms. Tejshree Dixit, Ms. Snehal Nikhate")
st.markdown("**Faculty Mentor:** Ms. Neeta Choudhary")
st.markdown("**Technical Reviewer:** Mr. Harsh Magar")