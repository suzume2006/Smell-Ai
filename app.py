import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sensor import sniff
from smell_model import describe

st.title("AI nose")
samples = json.load(open("samples.json"))
nose = joblib.load("nose.joblib")

choice = st.selectbox("Pick a smell", list(samples))
humidity = st.slider("Room humidity", 0.2, 0.8, 0.5)

if st.button("Sniff"):
    reading = sniff(samples[choice], np.random.default_rng(), humidity=humidity)

    st.subheader("Sensor channels")
    st.bar_chart(pd.DataFrame({"reaction": reading}, index=[f"S{i+1}" for i in range(8)]))

    probs = nose.predict_proba([reading])[0]
    best = int(np.argmax(probs))
    st.subheader("Nose guess")
    st.write(f"{nose.classes_[best]} ({probs[best]:.0%} confident)")

    st.subheader("Smell model says")
    words = describe(samples[nose.classes_[best]])
    st.write(", ".join(w for w, _ in words))
