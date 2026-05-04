import os
os.environ["KERAS_BACKEND"] = "torch"
import keras
import torch
print("Starting...")
DATASET_PATH = "data/PlantVillage/"
train_ds = keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(224, 224),
    batch_size=16,
    label_mode='categorical'
)
print("Data loaded!")

print("Building model...")
base_model = keras.applications.EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False
x = keras.layers.GlobalAveragePooling2D()(base_model.output)
x = keras.layers.Dense(256, activation='relu')(x)
x = keras.layers.Dropout(0.3)(x)
outputs = keras.layers.Dense(15, activation='softmax')(x)
model = keras.Model(inputs=base_model.input, outputs=outputs)
print("Model built!")

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
print("Model compiled!")

print("Starting fit (1 batch)...")
model.fit(train_ds.take(1), epochs=1)
print("Fit done!")
