import streamlit as st
import joblib

model = joblib.load("regression.joblib")
size = st.number_input("size", min_value=50, max_value=300)
nb_rooms = st.number_input("nb of rooms", min_value=0, max_value=10)
is_garden = st.number_input("is there a garden", min_value=0, max_value=1)

results = model.predict([[size, nb_rooms, is_garden]])
st.write(f"predicted price: {results[0]}")