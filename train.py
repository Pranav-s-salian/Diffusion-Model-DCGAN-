import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt


from genrator import build_generator
from descrimator import build_discriminator

def train_dcgan(epochs=20000, batch_size=128, latent_dim=100, save_interval=500):
    # Load CIFAR-10 dataset
    (x_train, _), (_, _) = tf.keras.datasets.mnist.load_data()
    x_train = np.expand_dims(x_train, axis=-1)  # shape (28,28,1)
    x_train = np.repeat(x_train, 3, axis=-1)    # fake 3 channels
    x_train = tf.image.resize(x_train, (32, 32))  # resize to (32,32,3)


    # Define models
    generator = build_generator(latent_dim)
    discriminator = build_discriminator()
    
    # Compile discriminator
    discriminator.compile(optimizer=tf.keras.optimizers.Adam(0.0002, 0.5),
                          loss="binary_crossentropy",
                          metrics=["accuracy"])
    
    # Build GAN
    z = layers.Input(shape=(latent_dim,))
    img = generator(z)
    discriminator.trainable = False
    validity = discriminator(img)
    gan = models.Model(z, validity)
    gan.compile(optimizer=tf.keras.optimizers.Adam(0.0002, 0.5), loss="binary_crossentropy")

    # Ensure images folder exists
    os.makedirs("images", exist_ok=True)

    # Training loop
    for epoch in range(1, epochs+1):
        # ---------------------
        # Train Discriminator
        # ---------------------
        idx = np.random.randint(0, x_train.shape[0], batch_size)
        real_imgs = tf.gather(x_train, idx)

        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        fake_imgs = generator.predict(noise, verbose=0)

        d_loss_real = discriminator.train_on_batch(real_imgs, np.ones((batch_size, 1)))
        d_loss_fake = discriminator.train_on_batch(fake_imgs, np.zeros((batch_size, 1)))
        d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

        # ---------------------
        # Train Generator
        # ---------------------
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        g_loss = gan.train_on_batch(noise, np.ones((batch_size, 1)))

        # Print progress
        print(f"{epoch} [D loss: {d_loss[0]:.4f}, acc.: {100*d_loss[1]:.2f}%] [G loss: {g_loss:.4f}]")

        # Save generated samples
        if epoch % save_interval == 0:
            save_images(generator, epoch, latent_dim)

# -------------------------------
# 4. Save Generated Images
# -------------------------------
def save_images(generator, epoch, latent_dim, examples=25):
    noise = np.random.normal(0, 1, (examples, latent_dim))
    gen_imgs = generator.predict(noise, verbose=0)

    # Rescale from [-1,1] to [0,1]
    gen_imgs = 0.5 * gen_imgs + 0.5

    fig, axs = plt.subplots(5, 5, figsize=(5, 5))
    cnt = 0
    for i in range(5):
        for j in range(5):
            axs[i, j].imshow(gen_imgs[cnt])
            axs[i, j].axis("off")
            cnt += 1
    fig.savefig(f"images/cifar10_{epoch}.png")
    plt.close()

# -------------------------------
# Run Training
# -------------------------------
if __name__ == "__main__":
    train_dcgan(epochs=10, batch_size=128, latent_dim=100, save_interval=5)