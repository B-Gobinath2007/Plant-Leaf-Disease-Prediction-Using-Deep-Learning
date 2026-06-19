import tensorflow as tf

IMG_SIZE = (224, 224)

dataset = tf.keras.preprocessing.image_dataset_from_directory(
    "data/PlantVillage",
    image_size=IMG_SIZE,
    batch_size=32
)

print("Dataset Loaded Successfully")
print(dataset)