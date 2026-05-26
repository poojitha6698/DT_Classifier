import streamlit as st
import pandas as pd
import joblib

from src.data_loader import load_data
from src.preprocessing import preprocess_data

from src.eda import correlation_heatmap
from src.eda import target_distribution
from src.eda import age_distribution
from src.eda import balance_distribution

# Page Config
st.set_page_config(page_title="Decision Tree Classification", layout="wide")

# Title
st.title("Decision Tree Classification ML Project")

# Load Dataset
df = load_data('dataset/Churn_Modelling.csv')

# Dataset Preview
st.subheader("Dataset Preview")
st.dataframe(df.head())

# Dataset Shape
st.subheader("Dataset Shape")
st.write(df.shape)

# Dataset Columns
st.subheader("Dataset Columns")
st.write(df.columns.tolist())

# Statistical Summary
st.subheader("Statistical Summary")
st.write(df.describe())

# Missing Values
st.subheader("Missing Values")
st.write(df.isnull().sum())

# Preprocessing
processed_df = preprocess_data(df.copy())

# EDA Section
st.header("Exploratory Data Analysis (EDA)")

# Target Distribution
st.subheader("Target Variable Distribution")
fig1 = target_distribution(processed_df)
st.pyplot(fig1)

# Age Distribution
st.subheader("Age Distribution")
fig2 = age_distribution(processed_df)
st.pyplot(fig2)

# Balance Distribution
st.subheader("Balance Distribution")
fig3 = balance_distribution(processed_df)
st.pyplot(fig3)

# Correlation Heatmap
st.subheader("Correlation Heatmap")
fig4 = correlation_heatmap(processed_df)
st.pyplot(fig4)

# Load Saved Model
model = joblib.load('saved_models/decision_tree_model.pkl')

scaler = joblib.load('saved_models/scaler.pkl')

# Prediction Section
st.header("Customer Churn Prediction")

credit_score = st.number_input("Credit Score")
geography = st.selectbox("Geography", [0,1,2])
gender = st.selectbox("Gender", [0,1])

age = st.number_input("Age")

tenure = st.number_input("Tenure")

balance = st.number_input("Balance")

num_products = st.number_input("Number of Products")

has_card = st.selectbox("Has Credit Card", [0,1])

active_member = st.selectbox("Is Active Member", [0,1])

salary = st.number_input("Estimated Salary")

if st.button("Predict"):

    input_data = [[
        credit_score,
        geography,
        gender,
        age,
        tenure,
        balance,
        num_products,
        has_card,
        active_member,
        salary
    ]]

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("Customer is likely to Exit")
    else:
        st.success("Customer is likely to Stay")