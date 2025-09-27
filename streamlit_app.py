import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt
import io
import os
from genrator import build_generator
from descrimator import build_discriminator

# Page configuration
st.set_page_config(
    page_title="DCGAN Image Generator",
    page_icon="🎨",
    layout="wide"
)

st.title("🎨 DCGAN Image Generator")
st.markdown("Generate synthetic images using Deep Convolutional Generative Adversarial Networks")

# Sidebar for controls
st.sidebar.header("Controls")

# Model parameters
latent_dim = st.sidebar.slider("Latent Dimension", 50, 200, 100, 10)
num_images = st.sidebar.slider("Number of Images to Generate", 1, 25, 9)
random_seed = st.sidebar.number_input("Random Seed (optional)", value=None, help="Set a seed for reproducible results")

# Grid layout
if num_images <= 4:
    grid_cols = 2
    grid_rows = 2
elif num_images <= 9:
    grid_cols = 3
    grid_rows = 3
elif num_images <= 16:
    grid_cols = 4
    grid_rows = 4
else:
    grid_cols = 5
    grid_rows = 5

# Initialize session state for models
if 'generator' not in st.session_state:
    st.session_state.generator = None
if 'discriminator' not in st.session_state:
    st.session_state.discriminator = None

# Model loading section
st.sidebar.subheader("Model Management")

if st.sidebar.button("Initialize Models"):
    with st.spinner("Initializing models..."):
        try:
            st.session_state.generator = build_generator(latent_dim)
            st.session_state.discriminator = build_discriminator()
            st.sidebar.success("Models initialized successfully!")
        except Exception as e:
            st.sidebar.error(f"Error initializing models: {str(e)}")

# Load saved weights if available
model_files = []
if os.path.exists("models"):
    model_files = [f for f in os.listdir("models") if f.endswith('.h5') or f.endswith('.weights.h5')]

if model_files:
    st.sidebar.subheader("Load Trained Weights")
    selected_model = st.sidebar.selectbox("Select model weights", ["None"] + model_files)
    
    if st.sidebar.button("Load Weights") and selected_model != "None":
        if st.session_state.generator is not None:
            try:
                st.session_state.generator.load_weights(f"models/{selected_model}")
                st.sidebar.success("Weights loaded successfully!")
            except Exception as e:
                st.sidebar.error(f"Error loading weights: {str(e)}")
        else:
            st.sidebar.error("Please initialize models first!")

# Training section
st.sidebar.subheader("Training")
train_epochs = st.sidebar.slider("Training Epochs", 1, 100, 10)
batch_size = st.sidebar.slider("Batch Size", 32, 256, 128, 32)

if st.sidebar.button("Start Training"):
    if st.session_state.generator is not None and st.session_state.discriminator is not None:
        with st.spinner("Training in progress..."):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Import and run training function
            from train import train_dcgan
            
            # Create a custom training function that updates the UI
            def train_with_progress(epochs, batch_size, latent_dim, save_interval=5):
                # Load MNIST dataset
                (x_train, _), (_, _) = tf.keras.datasets.mnist.load_data()
                x_train = np.expand_dims(x_train, axis=-1)
                x_train = np.repeat(x_train, 3, axis=-1)
                x_train = tf.image.resize(x_train, (32, 32))
                
                # Use existing models from session state
                generator = st.session_state.generator
                discriminator = st.session_state.discriminator
                
                # Compile discriminator
                discriminator.compile(optimizer=tf.keras.optimizers.Adam(0.0002, 0.5),
                                      loss="binary_crossentropy",
                                      metrics=["accuracy"])
                
                # Build GAN
                z = tf.keras.layers.Input(shape=(latent_dim,))
                img = generator(z)
                discriminator.trainable = False
                validity = discriminator(img)
                gan = tf.keras.models.Model(z, validity)
                gan.compile(optimizer=tf.keras.optimizers.Adam(0.0002, 0.5), loss="binary_crossentropy")
                
                # Ensure models folder exists
                os.makedirs("models", exist_ok=True)
                
                # Training loop
                for epoch in range(1, epochs+1):
                    # Train Discriminator
                    idx = np.random.randint(0, x_train.shape[0], batch_size)
                    real_imgs = tf.gather(x_train, idx)
                    
                    noise = np.random.normal(0, 1, (batch_size, latent_dim))
                    fake_imgs = generator.predict(noise, verbose=0)
                    
                    d_loss_real = discriminator.train_on_batch(real_imgs, np.ones((batch_size, 1)))
                    d_loss_fake = discriminator.train_on_batch(fake_imgs, np.zeros((batch_size, 1)))
                    d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)
                    
                    # Train Generator
                    noise = np.random.normal(0, 1, (batch_size, latent_dim))
                    g_loss = gan.train_on_batch(noise, np.ones((batch_size, 1)))
                    
                    # Update progress
                    progress = epoch / epochs
                    progress_bar.progress(progress)
                    status_text.text(f"Epoch {epoch}/{epochs} - D loss: {d_loss[0]:.4f}, G loss: {g_loss:.4f}")
                
                # Save final model
                generator.save_weights("models/generator_final.weights.h5")
                discriminator.save_weights("models/discriminator_final.weights.h5")
                
                return generator, discriminator
            
            try:
                trained_gen, trained_disc = train_with_progress(train_epochs, batch_size, latent_dim)
                st.session_state.generator = trained_gen
                st.session_state.discriminator = trained_disc
                st.success("Training completed successfully!")
            except Exception as e:
                st.error(f"Training error: {str(e)}")
    else:
        st.sidebar.error("Please initialize models first!")

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("Generated Images")
    
    if st.button("Generate Images", type="primary"):
        if st.session_state.generator is not None:
            with st.spinner("Generating images..."):
                try:
                    # Set random seed if provided
                    if random_seed is not None:
                        np.random.seed(random_seed)
                    
                    # Generate random noise
                    noise = np.random.normal(0, 1, (num_images, latent_dim))
                    
                    # Generate images
                    generated_images = st.session_state.generator.predict(noise, verbose=0)
                    
                    # Rescale images from [-1,1] to [0,1]
                    generated_images = 0.5 * generated_images + 0.5
                    generated_images = np.clip(generated_images, 0, 1)
                    
                    # Display images in a grid
                    fig, axes = plt.subplots(grid_rows, grid_cols, figsize=(12, 12))
                    axes = axes.flatten() if num_images > 1 else [axes]
                    
                    for i in range(grid_rows * grid_cols):
                        if i < num_images:
                            axes[i].imshow(generated_images[i])
                            axes[i].axis('off')
                            axes[i].set_title(f'Image {i+1}')
                        else:
                            axes[i].axis('off')
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    
                    # Save images
                    os.makedirs("generated", exist_ok=True)
                    for i, img in enumerate(generated_images[:num_images]):
                        img_pil = Image.fromarray((img * 255).astype(np.uint8))
                        img_pil.save(f"generated/generated_{i+1}.png")
                    
                    st.success(f"Generated {num_images} images! Saved to 'generated' folder.")
                    
                except Exception as e:
                    st.error(f"Error generating images: {str(e)}")
        else:
            st.error("Please initialize the generator model first!")

with col2:
    st.header("Model Info")
    
    if st.session_state.generator is not None:
        st.success("✅ Generator: Loaded")
        
        # Display model summary
        if st.button("Show Generator Summary"):
            st.text("Generator Architecture:")
            # Capture model summary
            summary_buffer = io.StringIO()
            st.session_state.generator.summary(print_fn=lambda x: summary_buffer.write(x + '\n'))
            summary_string = summary_buffer.getvalue()
            st.text(summary_string)
    else:
        st.error("❌ Generator: Not loaded")
    
    if st.session_state.discriminator is not None:
        st.success("✅ Discriminator: Loaded")
        
        if st.button("Show Discriminator Summary"):
            st.text("Discriminator Architecture:")
            summary_buffer = io.StringIO()
            st.session_state.discriminator.summary(print_fn=lambda x: summary_buffer.write(x + '\n'))
            summary_string = summary_buffer.getvalue()
            st.text(summary_string)
    else:
        st.error("❌ Discriminator: Not loaded")

# Display existing generated images
st.header("Previously Generated Images")
if os.path.exists("images"):
    image_files = [f for f in os.listdir("images") if f.endswith('.png')]
    if image_files:
        selected_image = st.selectbox("Select an image to view:", image_files)
        if selected_image:
            img = Image.open(f"images/{selected_image}")
            st.image(img, caption=selected_image, use_column_width=True)
    else:
        st.info("No training images found. Run training to generate sample images.")
else:
    st.info("No images folder found. Run training first.")

# Footer
st.markdown("---")
st.markdown("Built with Streamlit • DCGAN Image Generator")