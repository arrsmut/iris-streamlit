import streamlit as st
from predict import predict_species

st.title("Iris Prediction App")
st.subheader("s31385 | s30420")

st.write("Enter the measurements of an iris flower: ")

sepal_length = st.number_input("Sepal Length (cm)")
sepal_width = st.number_input("Sepal Width (cm)")
petal_length = st.number_input("Petal Length (cm)")
petal_width = st.number_input("Petal Width (cm)")

if st.button("Predict"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    predicted_species = predict_species(features)
    st.success(f"Predicted species: {predicted_species}")