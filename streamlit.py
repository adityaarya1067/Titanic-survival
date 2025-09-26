import streamlit as st
import pandas as pd
import pickle

# Load saved scaler and model
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('rf_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Streamlit UI
st.title("Titanic Survival Prediction")

st.sidebar.header("Input Features")

# Input widgets
pclass = st.sidebar.selectbox("Pclass (1 = 1st, 2 = 2nd, 3 = 3rd)", [1, 2, 3])
sex = st.sidebar.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
age = st.sidebar.slider("Age", 0, 100, 25)
fare = st.sidebar.number_input("Fare", min_value=0.0, value=72.5)
embarked = st.sidebar.selectbox("Embarked (0=S, 1=C, 2=Q)", [0, 1, 2])
family_members = st.sidebar.number_input("Number of Family Members", min_value=0, value=1)

# Build input dataframe
input_data = pd.DataFrame([{
    'Pclass': pclass,
    'Sex': sex,
    'Age': age,
    'Fare': fare,
    'Embarked': embarked,
    'family_members': family_members
}])

# Columns used for training
feature_cols = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 'family_members']
input_data = input_data[feature_cols]

# Scale numeric columns only
num_cols = ['Age', 'Fare', 'Pclass', 'family_members']
input_data[num_cols] = scaler.transform(input_data[num_cols])

# Prediction
prediction = model.predict(input_data)
prediction_proba = model.predict_proba(input_data)[0][1]

st.subheader("Prediction")
st.write("Survival:", "Yes" if prediction[0] == 1 else "No")
st.write(f"Probability of Survival: {prediction_proba*100:.2f}%")
