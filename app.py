import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from PIL import Image

BASE = Path(__file__).parent
MODELS = BASE / "models"

st.set_page_config(page_title="AgriSmart", page_icon="🌱", layout="wide")
st.title("🌱 AgriSmart")
st.caption("AI-Based Crop Recommendation, Fertilizer Recommendation & Plant Disease Detection")

def load_model(name):
    p = MODELS / name
    return joblib.load(p) if p.exists() else None

page = st.sidebar.radio("Select Module", [
    "🏠 Home", "🌾 Crop Recommendation",
    "🧪 Fertilizer Recommendation", "🍃 Plant Disease Detection"
])

if page == "🏠 Home":
    st.subheader("AI-Powered Agricultural Decision Support")
    st.write("AgriSmart combines Machine Learning and Deep Learning for crop selection, fertilizer recommendation and plant disease classification.")
    a,b,c = st.columns(3)
    a.metric("Module 1", "Crop Recommendation")
    b.metric("Module 2", "Fertilizer Recommendation")
    c.metric("Module 3", "Disease Detection")

elif page == "🌾 Crop Recommendation":
    st.header("🌾 Crop Recommendation")
    c1,c2 = st.columns(2)
    with c1:
        N=st.number_input("Nitrogen (N)",0.0,300.0,90.0)
        P=st.number_input("Phosphorus (P)",0.0,300.0,42.0)
        K=st.number_input("Potassium (K)",0.0,300.0,43.0)
        temperature=st.number_input("Temperature (°C)",-10.0,60.0,25.0)
    with c2:
        humidity=st.number_input("Humidity (%)",0.0,100.0,80.0)
        ph=st.number_input("Soil pH",0.0,14.0,6.5)
        rainfall=st.number_input("Rainfall (mm)",0.0,5000.0,200.0)
    if st.button("Recommend Crop", type="primary"):
        model=load_model("crop_model.pkl")
        if model is None: st.error("Crop model not found. Run training/train_crop.py.")
        else:
            X=pd.DataFrame([{"N":N,"P":P,"K":K,"temperature":temperature,"humidity":humidity,"ph":ph,"rainfall":rainfall}])
            st.success(f"Recommended Crop: **{model.predict(X)[0]}**")

elif page == "🧪 Fertilizer Recommendation":
    st.header("🧪 Fertilizer Recommendation")
    crops=["rice","maize","chickpea","kidneybeans","pigeonpeas","mungbean","blackgram","lentil","banana","mango","cotton","jute","coffee","apple","orange"]
    crop=st.selectbox("Crop",crops)
    c1,c2=st.columns(2)
    with c1:
        N=st.number_input("Nitrogen (N)",0.0,300.0,50.0)
        P=st.number_input("Phosphorus (P)",0.0,300.0,50.0)
    with c2:
        K=st.number_input("Potassium (K)",0.0,300.0,50.0)
    if st.button("Recommend Fertilizer", type="primary"):
        model=load_model("fertilizer_model.pkl")
        if model is None: st.error("Fertilizer model not found. Run training/train_fertilizer.py.")
        else:
            X=pd.DataFrame([{"N":N,"P":P,"K":K,"crop":crop}])
            st.success(f"Recommended Fertilizer: **{model.predict(X)[0]}**")

else:
    st.header("🍃 Plant Disease Detection")
    uploaded=st.file_uploader("Upload a plant leaf image",type=["jpg","jpeg","png"])
    if uploaded:
        image=Image.open(uploaded).convert("RGB")
        st.image(image,caption="Uploaded Leaf",width=400)
        if st.button("Detect Disease",type="primary"):
            try:
                from tensorflow.keras.models import load_model
                from tensorflow.keras.preprocessing.image import img_to_array
                mp=MODELS/"disease_model.keras"; cp=MODELS/"disease_classes.pkl"
                if not mp.exists() or not cp.exists():
                    st.error("Disease model not found. Run training/train_disease.py.")
                else:
                    model=load_model(mp); classes=joblib.load(cp)
                    size=tuple(model.input_shape[1:3])
                    arr=img_to_array(image.resize(size))/255.0
                    probs=model.predict(np.expand_dims(arr,0),verbose=0)[0]
                    i=int(np.argmax(probs))
                    st.success(f"Prediction: **{classes[i]}**")
                    st.metric("Confidence",f"{probs[i]*100:.2f}%")
            except Exception as e:
                st.error(f"Prediction error: {e}")
