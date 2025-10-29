
import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image

MODEL_PATH = "intel_cnn_model.h5"

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

model = load_model()
st.title("🌍 Intel Image Classification (CNN)")
st.write("Upload an image and let the model classify it!")

class_labels = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image_disp = Image.open(uploaded_file).convert("RGB")
    st.image(image_disp, caption="Uploaded Image", use_container_width=True)

    model_input_shape = model.input_shape  
    target_size = model_input_shape[1:3]   

 
    img = image_disp.resize(target_size)        
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  
    img_array = img_array / 255.0  
    
    try:
        st.write("🔍 Predicting...")
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions[0])
        confidence = np.max(predictions[0]) * 100

        st.success(f"✅ Predicted Class: **{class_labels[predicted_index].capitalize()}**")
        st.info(f"Confidence: {confidence:.2f}%")

    except ValueError as e:
        st.error(f"❌ Shape mismatch error: {e}")
        st.write(f"Expected input shape: {model_input_shape}")
        st.write(f"Your uploaded image processed shape: {img_array.shape}")

else:
    st.warning("Please upload an image to get started.")
