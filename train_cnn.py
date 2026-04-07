import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import joblib

# Dataset path
dataset_path = r"C:\Users\Teju\Downloads\archive (1) (1)\Baby Cry Sence Dataset"

# Parameters
max_len = 100  # Max length for MFCC
n_mfcc = 40

features = []
labels = []

for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)
    if os.path.isdir(folder_path):
        for file in os.listdir(folder_path):
            if file.endswith(".wav"):
                file_path = os.path.join(folder_path, file)
                try:
                    audio, sr = librosa.load(file_path, sr=22050)
                    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
                    # Pad or truncate to max_len
                    if mfcc.shape[1] < max_len:
                        mfcc = np.pad(mfcc, ((0, 0), (0, max_len - mfcc.shape[1])), mode='constant')
                    else:
                        mfcc = mfcc[:, :max_len]
                    features.append(mfcc)
                    labels.append(folder)
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")

X = np.array(features)
y = np.array(labels)

print("Total samples:", len(X))
print("Shape of X:", X.shape)

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)

# Save encoder
joblib.dump(encoder, 'label_encoder.pkl')

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

# Reshape for CNN (add channel dimension)
X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# Build CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(n_mfcc, max_len, 1)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(encoder.classes_), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))

# Save model
model.save('infant_cry_cnn_model.h5')

print("Model saved as infant_cry_cnn_model.h5")

# Evaluate
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy * 100:.2f}%")