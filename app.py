
import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Set page configuration for better UX and color theory
st.set_page_config(
    page_title="Iris Species Predictor",
    page_icon="🌸",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling (optional, but can enhance UX)
st.markdown("""
    <style>
    .reportview-container .main .block-container {
        padding-top: 2rem;
        padding-right: 1rem;
        padding-left: 1rem;
        padding-bottom: 2rem;
    }
    h1 {
        color: #2e8b57; /* Sea Green for title */
        text-align: center;
    }
    h2 {
        color: #3cb371; /* Medium Sea Green for subheadings */
    }
    .stSlider > label {
        font-size: 1.1em;
        font-weight: bold;
        color: #4682b4; /* SteelBlue for slider labels */
    }
    .stButton > button {
        background-color: #2e8b57; /* Sea Green */
        color: white;
        font-size: 1.2em;
        padding: 0.8em 1.5em;
        border-radius: 0.5em;
        border: none;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background-color: #3cb371; /* Slightly lighter green on hover */
        transform: scale(1.02);
    }
    .stSuccess {
        background-color: #e6ffe6; /* Light pastel green */
        color: #2e8b57; /* Darker green for text */
        border-left: 5px solid #2e8b57;
        padding: 1em;
        border-radius: 5px;
        font-size: 1.2em;
        font-weight: bold;
    }
    .stError {
        background-color: #ffe6e6; /* Light pastel red */
        color: #cc0000; /* Darker red for text */
        border-left: 5px solid #cc0000;
        padding: 1em;
        border-radius: 5px;
        font-size: 1.2em;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)


# Load the KNN model and Label Encoder
try:
    # Assuming these files are in the current working directory
    with open('final_knn_model.pkl', 'rb') as f:
        knn_model = joblib.load(f)
    with open('label_encoder_species.pkl', 'rb') as f:
        label_encoder = joblib.load(f)
    st.sidebar.success("Model and encoder loaded.")
except FileNotFoundError:
    st.error("Error: Model files not found. Please ensure 'final_knn_model.pkl' and 'label_encoder_species.pkl' are in the correct directory.")
    st.stop()

# --- Main Page Content ---
st.title('🌸 Iris Flower Species Predictor')

st.markdown("""
    Welcome to the Iris Flower Species Predictor!
    Adjust the sliders on the sidebar to input the measurements of an Iris flower,
    and let our machine learning model predict its species.
    """, unsafe_allow_html=True)

st.write(" ") # Separator for visual spacing

# --- Sidebar for Input Features ---
st.sidebar.header('Flower Measurements (cm)')
st.sidebar.markdown('Adjust the sliders below to set the dimensions of the Iris flower.')

# Create input fields for the features in the sidebar
sepal_length = st.sidebar.slider('Sepal Length', 0.0, 10.0, 5.0, help='Length of the sepal in centimeters')
sepal_width = st.sidebar.slider('Sepal Width', 0.0, 10.0, 3.0, help='Width of the sepal in centimeters')
petal_length = st.sidebar.slider('Petal Length', 0.0, 10.0, 4.0, help='Length of the petal in centimeters')
petal_width = st.sidebar.slider('Petal Width', 0.0, 10.0, 1.0, help='Width of the petal in centimeters')

# --- Prediction Button and Output in Main Area ---
st.subheader('Prediction Result')

if st.button('Predict Species'):
    # Create a DataFrame for the input features
    input_data = pd.DataFrame([{
        'sepal length (cm)': sepal_length,
        'sepal width (cm)': sepal_width,
        'petal length (cm)': petal_length,
        'petal width (cm)': petal_width
    }])

    # Make prediction
    prediction_numeric = knn_model.predict(input_data)

    # Inverse transform the numerical prediction to the original species name
    predicted_species = label_encoder.inverse_transform(prediction_numeric)

    st.success(f'The predicted Iris species is: **{predicted_species[0]}** 🌺') # Added flower emoji
    st.balloons() # Added rising balloons animation

st.write(" ")
st.markdown("Developed with Streamlit and Machine Learning.")
