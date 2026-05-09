import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

st.title("📈 Analytics Dashboard")

# Sample data
labels = ['Real Images', 'Deepfake Images']
values = [70, 30]

# Pie chart
fig, ax = plt.subplots()

ax.pie(
    values,
    labels=labels,
    autopct='%1.1f%%'
)

st.pyplot(fig)

# Bar chart
st.subheader("Detection Statistics")

categories = ['Real', 'Fake']
counts = [70, 30]

fig2, ax2 = plt.subplots()

ax2.bar(categories, counts)

ax2.set_ylabel("Count")

st.pyplot(fig2)

# Stats
st.subheader("System Summary")

st.write("Total Images Processed: 100")
st.write("Real Images Detected: 70")
st.write("Deepfake Images Detected: 30")

st.success("Analytics Loaded Successfully")