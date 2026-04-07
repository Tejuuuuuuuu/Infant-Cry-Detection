import librosa
import librosa.display
import matplotlib.pyplot as plt

audio_path = "test2.wav"

audio, sr = librosa.load(audio_path)

plt.figure(figsize=(10,4))
librosa.display.waveshow(audio, sr=sr)

plt.title("Baby Cry Waveform")
plt.xlabel("Time")
plt.ylabel("Amplitude")

plt.show()