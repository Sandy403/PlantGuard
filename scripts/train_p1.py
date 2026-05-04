print("SCRIPT START")
import os
os.environ["KERAS_BACKEND"] = "torch"
print("BACKEND SET TO TORCH")

import json
import numpy as np
print("NUMPY IMPORTED")
import matplotlib.pyplot as plt
print("MATPLOTLIB IMPORTED")
import seaborn as sns
print("SEABORN IMPORTED")
import torch
print("TORCH IMPORTED")
import keras
print("KERAS IMPORTED")

print("GPU Available:", torch.cuda.is_available())

DATASET_PATH = "data/PlantVillage/"
MODELS_DIR = "backend/models/"
os.makedirs(MODELS_DIR, exist_ok=True)

print("Loading dataset...")
train_ds = keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(224, 224),
    batch_size=16,
    label_mode='categorical'
)
print("Dataset loaded!")

base_model = keras.applications.EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
print("Base model built!")
base_model.trainable = False

x = keras.layers.GlobalAveragePooling2D()(base_model.output)
x = keras.layers.Dense(256, activation='relu')(x)
x = keras.layers.Dropout(0.3)(x)
outputs = keras.layers.Dense(15, activation='softmax')(x)
model = keras.Model(inputs=base_model.input, outputs=outputs)

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
print("Model compiled!")

print("Starting fit...")
model.fit(train_ds, epochs=1)
print("Fit done!")
