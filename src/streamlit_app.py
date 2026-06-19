import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model(
    "models/mobilenet_leaf_model.keras"
)

class_names = [
    "Pepper__bell__Bacterial_spot",
    "Pepper__bell__healthy",
    "Potato__Early_blight",
    "Potato__healthy",
    "Potato__Late_blight",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato_Target_Spot",
    "Tomato_Tomato_mosaic_virus",
    "Tomato_Tomato_YellowLeaf_Curl_Virus"
]

st.title("🌿 Leaf Disease Prediction")

uploaded_file = st.file_uploader(
    "Upload Leaf Image",
    type=["jpg","jpeg","png"]
)

if uploaded_file:

    st.image(uploaded_file)

    img = image.load_img(
        uploaded_file,
        target_size=(224,224)
    )

    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    pred = model.predict(img_array)

    disease = class_names[np.argmax(pred)]
    confidence = np.max(pred) * 100

    st.success(f"Disease: {disease}")
    st.info(f"Confidence: {confidence:.2f}%")