import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

# Load model
model = YOLO("best.pt")

st.title("Brain Tumor Segmentation using YOLOv8")
st.write("Upload an MRI image to detect brain tumor.")

uploaded_file = st.file_uploader("Choose an MRI Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    # Convert to numpy array
    img_array = np.array(image)
    
    # Run prediction
    results = model(img_array)
    
    # Plot results
    annotated_frame = results[0].plot()
    
    st.image(annotated_frame, caption="Segmented Output", use_column_width=True)
