import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from PIL import Image
import os

# Load trained model
model = load_model("audio_cnn_model.h5")

IMG_SIZE = 128

def create_spectrogram(audio_path):
    y, sr = librosa.load(audio_path)

    plt.figure(figsize=(3,3))
    librosa.display.specshow(librosa.feature.melspectrogram(y=y, sr=sr), sr=sr)

    file_name = "temp.png"
    plt.axis('off')
    plt.savefig(file_name, bbox_inches='tight', pad_inches=0)
    plt.close()

    return file_name


def predict(audio_path):

    img_path = create_spectrogram(audio_path)

    img = Image.open(img_path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))

    # Convert to numpy array
    img = np.array(img)

    # Normalize
    img = img / 255.0

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    if prediction[0][0] > 0.5:
        print("Prediction: FAKE")
    else:
        print("Prediction: REAL")

    os.remove(img_path)


# Test prediction
predict("test.wav")