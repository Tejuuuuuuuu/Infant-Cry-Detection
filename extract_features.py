import os
import librosa
import numpy as np

dataset_path = r"C:\Users\Teju\Downloads\archive (1) (1)\Baby Cry Sence Dataset"

features = []
labels = []

for folder in os.listdir(dataset_path):

    folder_path = os.path.join(dataset_path, folder)

    for file in os.listdir(folder_path):

        if file.endswith(".wav"):

            file_path = os.path.join(folder_path, file)

            audio, sr = librosa.load(file_path)

            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)

            mfcc = np.mean(mfcc.T, axis=0)

            features.append(mfcc)
            labels.append(folder)

print("Total samples:", len(features))

if len(features) > 0:
    print("Example feature shape:", features[0].shape)