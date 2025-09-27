import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# -------------------------------
# 1. Build Generator
# -------------------------------
def build_generator(latent_dim=100):
    model = models.Sequential(name="Generator")
    model.add(layers.Dense(256*4*4, input_dim=latent_dim))
    model.add(layers.Reshape((4, 4, 256)))
    
    model.add(layers.Conv2DTranspose(256, kernel_size=4, strides=2, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    
    model.add(layers.Conv2DTranspose(128, kernel_size=4, strides=2, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    
    model.add(layers.Conv2DTranspose(64, kernel_size=4, strides=2, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    
    # Output: 32x32x3 (colored image)
    model.add(layers.Conv2DTranspose(3, kernel_size=3, padding="same", activation="tanh"))
    return model

# -------------------------------
# 2. Build Discriminator
# -------------------------------
def build_discriminator(img_shape=(32, 32, 3)):
    model = models.Sequential(name="Discriminator")
    model.add(layers.Conv2D(64, kernel_size=4, strides=2, padding="same", input_shape=img_shape))
    model.add(layers.LeakyReLU(alpha=0.2))
    
    model.add(layers.Conv2D(128, kernel_size=4, strides=2, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(alpha=0.2))
    
    model.add(layers.Conv2D(256, kernel_size=4, strides=2, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(alpha=0.2))
    
    model.add(layers.Flatten())
    model.add(layers.Dense(1, activation="sigmoid"))
    return model