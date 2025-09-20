import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image  # type: ignore
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input  # type: ignore
import numpy as np
from PIL import Image  # Pillow for image handling
import pandas as pd
import json

# Set the page title and layout
st.set_page_config(page_title="Pashu Parichay", layout="centered")
st.title("🦬 Pashu Parichay")
st.markdown("Upload an image of a cattle or buffalo to identify its breed.")

# 1. Load the trained model (with caching to load only once)
@st.cache_resource 
def load_my_model():
    model = tf.keras.models.load_model('model/model_finetuned.h5')
    return model

# Load the model
with st.spinner('Loading model...'):
    model = load_my_model()

# 2. Load class names 
with open("model/class_names.json", "r") as f:
    class_names = json.load(f)

# 3. Load breed details from data.json
with open("model/data.json", "r") as f:
    breed_data = json.load(f)

# Create a lookup dictionary for quick access
breed_lookup = {item['breed']: item for item in breed_data}

# 4. Function to preprocess the uploaded image
def preprocess_image(uploaded_image):
    img = Image.open(uploaded_image).convert('RGB')
    img = img.resize((224, 224))
    
    # Convert to float32 and normalize to [0, 1]
    img_array = image.img_to_array(img)
    
    # Add batch dimension
    img_batch = np.expand_dims(img_array, axis=0)
    
    return img_batch, img

# 5. File uploader widget
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    
    processed_img, original_img = preprocess_image(uploaded_file)
    
    st.image(original_img, caption="Uploaded Image", use_container_width=True)
    st.write("")
    st.write("🔍 **Classifying...**")

    # Make prediction
    predictions = model.predict(processed_img)
    
    predicted_class_index = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_index]
    predicted_class_name = class_names[predicted_class_index]

    # Display prediction and confidence
    st.success(f"**Prediction:** {predicted_class_name}")
    st.info(f"**Confidence:** {confidence:.2%}") 

    # Display breed details if available
    if predicted_class_name in breed_lookup:
        breed_info = breed_lookup[predicted_class_name]
        st.markdown(f"### About {predicted_class_name}")
        st.markdown(f"**Characteristics:** {breed_info.get('characteristics', 'N/A')}")
        st.markdown(f"**Origin:** {breed_info.get('origin', 'N/A')}")
        milk_yield = breed_info.get("average_milk_yield_per_lactation_liters", {})
        st.markdown(f"**Average Milk Yield per Lactation:** {milk_yield.get('min', 'N/A')} - {milk_yield.get('max', 'N/A')} liters")
        diet_text = breed_info.get('typical_diet', '')
        if diet_text:
            st.markdown("**Typical Diet:**")
            for line in diet_text.split("\n"):
                line = line.strip()
                if line.startswith("•"):
                    st.markdown(f"- {line[1:].strip()}")
                else:
                    st.markdown(f"- {line}")
    else:
        st.warning("No additional information available for this breed.")
