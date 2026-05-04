import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, Model
import os

model_path = r"d:\Plant-Disease-Detection-main\Plant-Disease-Detection-main\backend\models\plant_disease_model.h5"
num_classes = 15

def create_model():
    base_model = EfficientNetB0(weights=None, include_top=False, input_shape=(224, 224, 3))
    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=outputs)
    return model

try:
    print("Creating model architecture...")
    model = create_model()
    print("Loading weights...")
    model.load_weights(model_path)
    print("Weights loaded successfully!")
    
    # Save it back - this will save it in the current environment's format
    new_model_path = r"d:\Plant-Disease-Detection-main\Plant-Disease-Detection-main\backend\models\plant_disease_model_fixed.h5"
    model.save(new_model_path)
    print(f"Model re-saved to {new_model_path}")
    
except Exception as e:
    print(f"Error: {e}")
