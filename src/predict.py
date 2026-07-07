from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent

model = joblib.load(BASE_DIR / "models" / "heart_disease_model.pkl")

print("Model Loaded Successfully!")