import streamlit as st

# Page settings
st.set_page_config(
    page_title="AI Deepfake Detection System",
    page_icon="🛡",
    layout="wide"
)

# Main title
st.title("🛡 AI Deepfake Detection System")

# Welcome text
st.markdown("""
## Welcome

This project detects whether an uploaded face image is:

- REAL
- DEEPFAKE

using Deep Learning and CNN models.

---

### Features

✅ Image Upload Detection  
✅ Deep Learning Prediction  
✅ Analytics Dashboard  
✅ CNN-based Classification  
✅ Streamlit Interactive UI  

---

### Dashboard Pages

Use the left sidebar to open:

- Dashboard
- Detection
- Analytics

""")

# Footer
st.success("System Ready")