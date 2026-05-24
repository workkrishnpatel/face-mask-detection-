import streamlit as st
import numpy as np
import cv2

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Load model
model = load_model("final_face_mask_model.h5")

# Title
st.title("😷 Face Mask Detection App")

st.write("Upload an image to check whether the person is wearing a mask or not.")

# File uploader
uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Read image
    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    image = cv2.imdecode(file_bytes, 1)

    # Display original image
    st.image(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        caption="Uploaded Image",
        use_container_width=True
    )

    # Preprocess image
    face = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    face = cv2.resize(face, (224, 224))

    face = face.astype("float32") / 255.0

    face = img_to_array(face)

    face = np.expand_dims(face, axis=0)

    # Prediction
    prediction = model.predict(face)[0]

    mask, withoutMask = prediction

    if mask > withoutMask:

        label = "Mask Detected 😷"

        confidence = mask * 100

        st.success(
            f"{label} ({confidence:.2f}% confidence)"
        )

    else:

        label = "No Mask Detected ❌"

        confidence = withoutMask * 100

        st.error(
            f"{label} ({confidence:.2f}% confidence)"
        )