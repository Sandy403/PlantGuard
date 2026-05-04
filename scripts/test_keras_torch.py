import os
os.environ["KERAS_BACKEND"] = "torch"
import keras
import torch
print("Keras version:", keras.__version__)
print("Keras backend:", keras.backend.backend())
print("Torch available:", torch.cuda.is_available())
