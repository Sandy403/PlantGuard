import tensorflow as tf
import os

model_path = r"d:\Plant-Disease-Detection-main\Plant-Disease-Detection-main\backend\models\plant_disease_model.h5"

try:
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path, compile=False)
    print("Model loaded successfully!")
    print(model.summary())
except Exception as e:
    print(f"Error: {e}")
