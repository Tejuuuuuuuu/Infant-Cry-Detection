import joblib
from train_model import model

joblib.dump(model, "baby_cry_model.pkl")

print("Model saved successfully!")