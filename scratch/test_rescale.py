import tensorflow as tf
import numpy as np
from PIL import Image
import os

model_path = r"d:\Plant-Disease-Detection-main\Plant-Disease-Detection-main\backend\models\plant_disease_model.h5"
image_path = r"D:\Plant-Disease-Detection-main\Plant-Disease-Detection-main\data\PlantVillage\Tomato_Bacterial_spot\00416648-be6e-4bd4-bc8d-82f43f8a7240___GCREC_Bact.Sp 3110.JPG"

model = tf.keras.models.load_model(model_path, compile=False)

def predict_with_rescale(rescale=True):
    img = Image.open(image_path).resize((224, 224)).convert('RGB')
    x = np.array(img, dtype=np.float32)
    if rescale:
        x = x / 255.0
    x = np.expand_dims(x, axis=0)
    preds = model.predict(x, verbose=0)
    return np.max(preds), np.argmax(preds)

conf_rescale, class_rescale = predict_with_rescale(rescale=True)
conf_no_rescale, class_no_rescale = predict_with_rescale(rescale=False)

print(f"With rescale (1/255): Confidence={conf_rescale:.4f}, Class={class_rescale}")
print(f"Without rescale: Confidence={conf_no_rescale:.4f}, Class={class_no_rescale}")
