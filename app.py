
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image


# Configure the sreamlit page
st.set_page_config(
    page_title="Skin Cancer Classification",
    page_icon="🔬",
    layout="centered"
)

# Define the eight skin Lesion Classes
class_names = [
    "AK", "BCC", "BKL", "DF",
    "MEL", "NV", "SCC", "VASC"
]

# Load the trained original CNN model


@st.cache_resource
def load_model():
    return tf.keras.models.load_model("skin_cancer_cnn.keras")


model = load_model()


# Display application title
st.title("🔬 Skin Cancer Classification")

# Display project description
st.write(
    "Upload a dermoscopic skin image "
    "to classify it into one of eight categories."
)

# Image upload
uploaded_file = st.file_uploader(
    "Choose a skin image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Open uploaded image
    image = Image.open(uploaded_file).convert("RGB")

    # Display image
    st.image(image, caption="Uploaded Skin Image", width=300)

    # Resize image
    resized_image = image.resize((224, 224))

    # Convert image to array
    image_array = np.array(resized_image, dtype=np.float32)

    # Normalise pixel values
    image_array = image_array / 255.0

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Predict button
    if st.button("Predict"):

        predictions = model.predict(image_array)

        predicted_index = np.argmax(predictions[0])
        predicted_class = class_names[predicted_index]
        confidence = predictions[0][predicted_index] * 100

        st.subheader("Prediction Result")
        st.write("Predicted class:", predicted_class)
        st.write(f"Model confidence: {confidence:.2f}%")

        st.warning(
            "Educational prototype only. "
            "This model is not clinically validated "
            "and must not be used for medical diagnosis."
        )
