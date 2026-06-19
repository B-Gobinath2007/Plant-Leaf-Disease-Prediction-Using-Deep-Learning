import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load model
model = model = tf.keras.models.load_model(
    "models/mobilenet_leaf_model.keras"
)

# Class names
class_names = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___healthy",
    "Potato___Late_blight",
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

# Image path
img_path = "src/0faca7fe-7254-4dfa-8388-bbc776338c9c___RS_Early.B 7929.JPG"

img = image.load_img(img_path, target_size=(224,224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

pred = model.predict(img_array)
print(pred)

predicted_index = np.argmax(pred)
predicted_class = class_names[predicted_index]
confidence = np.max(pred) * 100

print("\nPrediction Result")
print("-----------------")
print("Disease:", predicted_class)
print(f"Confidence: {confidence:.2f}%")