import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model("fruit_model.keras")

# Class names
classes = [
    "freshapples",
    "freshbanana",
    "freshoranges",
    "rottenapples",
    "rottenbanana",
    "rottenoranges"
]

# Enter image path
img_path = input("Enter image path: ")

# Load image
img = image.load_img(img_path, target_size=(150,150))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Prediction
prediction = model.predict(img_array)

predicted_class = classes[np.argmax(prediction)]
confidence = np.max(prediction) * 100

print("\nPrediction:", predicted_class)
print("Confidence: {:.2f}%".format(confidence))