import os
os.environ["KERAS_BACKEND"] = "torch"
print("Imports starting...")
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import torch
import keras
print("Imports done!")
print("Torch version:", torch.__version__)
print("Keras version:", keras.__version__)
print("GPU available:", torch.cuda.is_available())
