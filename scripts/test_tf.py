import tensorflow as tf
print("TensorFlow Version:", tf.__version__)
try:
    gpus = tf.config.list_physical_devices('GPU')
    print("GPUs Available:", gpus)
except AttributeError as e:
    print("Error accessing tf.config:", e)
    print("TF attributes:", dir(tf))
