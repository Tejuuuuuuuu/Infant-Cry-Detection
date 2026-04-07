import os
import librosa
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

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

X = np.array(features)
y = np.array(labels)

print("Total samples:", len(X))

# Encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42
)

print("Training model...")

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))