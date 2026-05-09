import streamlit as st
import numpy as np
import cv2

from tensorflow.keras.models import load_model
from PIL import Image

# -----------------------------
# Page Configuration
# -----------------------------
st.title("🛡 AI Deepfake Detection System")

st.write("""
Upload a face image to check whether it is:

- ✅ REAL
- ⚠ DEEPFAKE
""")

# -----------------------------
# Load Trained Model
# -----------------------------
model = load_model('models/deepfake_model.h5')

# -----------------------------
# Upload Image
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload Face Image",
    type=['jpg', 'jpeg', 'png']
)

# -----------------------------
# Process Image
# -----------------------------
if uploaded_file is not None:

    # Open image
    image = Image.open(uploaded_file).convert('RGB')

    # Display uploaded image
    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    # Convert image to numpy array
    img = np.array(image)

    # Resize image
    img = cv2.resize(img, (224, 224))

    # Normalize image
    img = img / 255.0

    # Expand dimensions for model
    img = np.expand_dims(img, axis=0)

    # -----------------------------
    # Prediction
    # -----------------------------
    prediction = model.predict(img)

    confidence = float(prediction[0][0])

    # -----------------------------
    # Display Result
    # -----------------------------
    st.subheader("Prediction Result")

    # Threshold Logic
    if confidence >= 0.60:

        st.error("⚠ Deepfake Detected")

        st.write(f"Fake Confidence Score: {confidence:.2f}")

        st.progress(int(confidence * 100))

    else:

        real_score = 1 - confidence

        st.success("✅ Real Image")

        st.write(f"Real Confidence Score: {real_score:.2f}")

        st.progress(int(real_score * 100))

    # -----------------------------
    # AI Details
    # -----------------------------
    st.markdown("---")

    st.subheader("Detection Details")

    st.write("Model Type: CNN Deep Learning")
    st.write("Image Size: 128 x 128")
    st.write("Classes: Real / Fake")

    # -----------------------------
    # Raw Prediction
    # -----------------------------
    st.subheader("AI Raw Prediction")

    st.code(f"Prediction Value: {confidence:.4f}")

    # -----------------------------
    # Interpretation
    # -----------------------------
    st.subheader("Prediction Interpretation")

    if confidence >= 0.60:

        st.write("""
The AI model detected characteristics commonly found
in manipulated or AI-generated images.
""")

    else:

        st.write("""
The AI model detected characteristics commonly found
in natural human face images.
""")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")

st.info("Deepfake Detection System using TensorFlow + Streamlit")