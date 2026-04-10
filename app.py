import streamlit as st
import numpy as np
import librosa
from tensorflow.keras.models import load_model
import joblib
import tempfile
import os

# Set page config
st.set_page_config(
    page_title="Infant Cry Detector",
    page_icon="👶",
    layout="wide",
    initial_sidebar_state="expanded"
)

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

# Sidebar
with st.sidebar:
    st.header("👶 About the App")
    st.markdown("""
    **Infant Cry Detection & Classification System**
    
    This AI-powered app analyzes infant crying sounds and classifies them into different need categories:
    
    - 🥄 **Hungry**
    - 😢 **Pain/Belly Pain**
    - 🛏️ **Tired/Sleepy**
    - 😨 **Scared**
    - ❄️ **Cold/Hot**
    - 🤢 **Discomfort/Burping**
    - 😔 **Lonely**
    
    Upload a .wav audio file and get instant prediction with confidence score!
    """)
    
    # Cute baby images
    st.markdown("### 🍼 Cute Babies")
    col1, col2 = st.columns(2)
    with col1:
        st.image("https://images.unsplash.com/photo-1476703993599-0035a21b17a9?ixlib=rb-4.0.3&auto=format&fit=crop&w=200&q=80", 
                width='content')
    
    
    st.markdown("---")
    st.markdown("**Built with:** Streamlit, TensorFlow, Librosa")

# Main content
st.title("👶 Infant Cry Detection & Classification System")

st.markdown("---")

# Layout with columns
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📤 Upload Audio File")
    st.markdown("Select a .wav file containing infant cry audio for analysis.")
    
    uploaded_file = st.file_uploader("Choose a .wav file", type=['wav'], label_visibility="collapsed")
    
    if uploaded_file is not None:
        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
        
        st.markdown("### 🎵 Audio Preview")
        st.audio(uploaded_file, format='audio/wav')
        
        st.markdown("### 🔍 Analysis")
        if st.button("🚀 Analyze Cry", use_container_width=True, type="primary"):
            with st.spinner("🔄 Processing audio and analyzing cry pattern..."):
                result, conf = predict_cry(tmp_path)
            
            if "Error" not in result:
                st.success(f"**Predicted Cry Type:** {result.replace('_', ' ').title()}")
                st.metric("Confidence Score", f"{conf:.1%}")
                
                # Progress bar for confidence
                st.progress(float(conf))
                
                # Additional info based on prediction
                cry_info = {
                    "hungry": "The baby might be hungry. Consider feeding time! 🍼",
                    "belly_pain": "Possible stomach discomfort. Check for gas or colic. 🤱",
                    "tired": "The baby seems sleepy. Time for a nap! 😴",
                    "scared": "The baby might be frightened. Provide comfort and security. 🤗",
                    "cold_hot": "Temperature discomfort detected. Check room temperature. 🌡️",
                    "discomfort": "General discomfort. Check diaper or position. 👶",
                    "burping": "Might need burping after feeding. 🥛",
                    "lonely": "The baby wants attention. Pick them up! 💕"
                }
                if result in cry_info:
                    st.info(cry_info[result])
            else:
                st.error(f"❌ {result}")
        
        # Clean up temp file
        os.unlink(tmp_path)

with col2:
    st.subheader("💡 Tips")
    st.markdown("""
    - Ensure audio is clear and contains only infant cry
    - .wav format works best
    - Recordings should be 2-5 seconds long
    - Avoid background noise for better accuracy
    """)
    
    st.markdown("### 📊 Model Info")
    st.markdown("""
    - **Architecture:** CNN
    - **Features:** MFCC
    - **Classes:** 8 cry types
    - **Accuracy:** ~84%
    """)

# Footer
st.markdown("---")
st.markdown("*Developed for better infant care through AI-powered cry analysis* 👨‍👩‍👧‍👦")

# Custom CSS for better styling
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #E6E6FA 0%, #FFB6C1 50%, #87CEEB 100%);
        background-attachment: fixed;
    }
    .stTitle {
        color: #4B0082;
        text-align: center;
        font-family: 'Comic Sans MS', cursive, sans-serif;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .stMarkdown h1 {
        color: #4B0082 !important;
        font-family: 'Comic Sans MS', cursive, sans-serif;
    }
    .stMarkdown h3 {
        color: #8B4513;
        font-family: 'Arial', sans-serif;
    }
    .stButton>button {
        background: linear-gradient(45deg, #FF69B4, #00BFFF);
        color: white;
        border-radius: 20px;
        font-weight: bold;
        font-size: 16px;
        border: none;
        padding: 10px 20px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .stButton>button:hover {
        background: linear-gradient(45deg, #FF1493, #1E90FF);
        transform: scale(1.05);
        box-shadow: 0 6px 12px rgba(0,0,0,0.3);
    }
    .stSuccess {
        background: linear-gradient(135deg, #98FB98, #F0FFF0);
        border: 2px solid #32CD32;
        border-radius: 15px;
        color: #006400;
        font-weight: bold;
    }
    .stInfo {
        background: linear-gradient(135deg, #87CEEB, #E0FFFF);
        border: 2px solid #1E90FF;
        border-radius: 15px;
        color: #00008B;
        font-weight: bold;
    }
    .stError {
        background: linear-gradient(135deg, #FFB6C1, #FFF0F5);
        border: 2px solid #FF69B4;
        border-radius: 15px;
        color: #8B0000;
        font-weight: bold;
    }
    .css-1d391kg {  /* Sidebar */
        background: linear-gradient(180deg, #FFF8DC, #F5DEB3);
        border-radius: 15px;
        padding: 10px;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .stImage {
        border-radius: 15px;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #FF69B4, #00BFFF);
        border-radius: 10px;
    }
    .metric-container {
        background: rgba(255, 255, 255, 0.8);
        border-radius: 10px;
        padding: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)