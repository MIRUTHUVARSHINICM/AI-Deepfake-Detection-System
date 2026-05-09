import streamlit as st

st.title("📊 Dashboard Overview")

st.markdown("""
# AI Deepfake Detection Dashboard

This system uses Deep Learning to detect:

- REAL Images
- FAKE / Deepfake Images

The project is built using:

- TensorFlow
- CNN
- OpenCV
- Streamlit

---

## Features

✅ Deepfake Detection  
✅ Image Upload  
✅ AI Prediction  
✅ Analytics Dashboard  
✅ Visualization System  

---

## How It Works

1. Upload Image
2. CNN Model Processes Image
3. System Predicts Real/Fake
4. Confidence Score Displayed
""")

st.success("Dashboard Loaded Successfully")