from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Load model
model = load_model("models/truelens_image_model_final.h5")

def predict_image(img_path):
    img = Image.open(img_path).convert("RGB").resize((224, 224))
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    pred = model.predict(arr)[0][0]
    fake_prob = float(pred)
    real_prob = 1 - fake_prob

    if fake_prob > 0.5:
        label = "AI-Generated (Fake)"
    else:
        label = "Authentic (Real)"
    
    print(f"Image: {img_path}")
    print(f"Prediction: {label}")
    print(f"Fake Probability: {fake_prob*100:.2f}%")
    print(f"Real Probability: {real_prob*100:.2f}%")

# Example usage
predict_image(r"C:\Users\DELL\Desktop\TrueLens_Image\dataset\real\pexels-photo-220453.jpeg")
predict_image(r"C:\Users\DELL\Desktop\TrueLens_Image\dataset\fake\test_fake.jpg")

