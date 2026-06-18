import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("crop_disease_model.h5")

# Class names
class_names = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy"
]

# Page config
st.set_page_config(page_title="Crop Disease Detection", page_icon="🌿")

# Title
st.title("🌿 AI Crop Disease Detection")
st.write("Upload a photo of a plant leaf and the AI will identify the disease.")

# Upload image
uploaded_file = st.file_uploader(
    "Choose a leaf image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Open image
    image = Image.open(uploaded_file)

    # Convert to RGB (fixes crash if image is RGBA or grayscale)
    image = image.convert("RGB")

    # Display image
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Resize to match model input
    image = image.resize((224, 224))

    # Convert to numpy array
    image_array = np.array(image)

    # Normalize pixel values to 0-1
    image_array = image_array / 255.0

    # Add batch dimension (1, 224, 224, 3)
    image_array = np.expand_dims(image_array, axis=0)

    # Run prediction
    prediction = model.predict(image_array)

    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    # Show results
    st.success(f"🔍 Prediction: **{predicted_class.replace('_', ' ')}**")
    st.info(f"📊 Confidence: {confidence:.2f}%")

    # Show warning if confidence is low
    if confidence < 60:
        st.warning("⚠️ Low confidence — please try a clearer photo of the leaf.")