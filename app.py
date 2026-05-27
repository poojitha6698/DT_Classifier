import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn import tree

from src.data_loader import load_data

from src.preprocessing import preprocess_data

from src.eda import (
    plot_target_distribution,
    plot_age_distribution,
    plot_balance_distribution,
    plot_heatmap
)

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Decision Tree Classification",
    layout="wide"
)

st.title("Decision Tree Classification ML Project")

# ==========================================
# LOAD DATASET
# ==========================================

df = load_data('dataset/Churn_Modelling.csv')

# ==========================================
# DATASET DETAILS
# ==========================================

st.subheader("Dataset Preview")

st.dataframe(df.head())

st.subheader("Dataset Shape")

st.write(df.shape)

st.subheader("Dataset Columns")

st.write(df.columns.tolist())

st.subheader("Statistical Summary")

st.write(df.describe())

st.subheader("Missing Values")

st.write(df.isnull().sum())

# ==========================================
# PREPROCESSING
# ==========================================

processed_df = preprocess_data(df.copy())

# ==========================================
# EDA
# ==========================================

st.header("Exploratory Data Analysis (EDA)")

st.subheader("Target Variable Distribution")

fig1 = plot_target_distribution(processed_df)

st.pyplot(fig1)

st.subheader("Age Distribution")

fig2 = plot_age_distribution(processed_df)

st.pyplot(fig2)

st.subheader("Balance Distribution")

fig3 = plot_balance_distribution(processed_df)

st.pyplot(fig3)

st.subheader("Correlation Heatmap")

fig4 = plot_heatmap(processed_df)

st.pyplot(fig4)

# ==========================================
# LOAD MODELS
# ==========================================

pre_model = joblib.load(
    'saved_models/pre_pruning_model.pkl'
)

post_model = joblib.load(
    'saved_models/post_pruning_model.pkl'
)

scaler = joblib.load(
    'saved_models/scaler.pkl'
)

# ==========================================
# MODEL SELECTION
# ==========================================

st.header("Select Model")

model_option = st.selectbox(
    "Choose Model",
    [
        "Pre Pruning Model",
        "Post Pruning Model"
    ]
)

if model_option == "Pre Pruning Model":
    model = pre_model
else:
    model = post_model

# ==========================================
# TREE VISUALIZATION
# ==========================================

st.header("Decision Tree Visualization")

fig, ax = plt.subplots(figsize=(25,12))

tree.plot_tree(
    model,
    filled=True,
    feature_names=[
        'CreditScore',
        'Geography',
        'Gender',
        'Age',
        'Tenure',
        'Balance',
        'NumOfProducts',
        'HasCrCard',
        'IsActiveMember',
        'EstimatedSalary'
    ],
    class_names=['Stay', 'Exit']
)

st.pyplot(fig)

# ==========================================
# PREDICTION SECTION
# ==========================================

st.header("Customer Churn Prediction")

credit_score = st.number_input("Credit Score")

geography = st.selectbox(
    "Geography",
    [0,1,2]
)

gender = st.selectbox(
    "Gender",
    [0,1]
)

age = st.number_input("Age")

tenure = st.number_input("Tenure")

balance = st.number_input("Balance")

num_products = st.number_input("Number of Products")

has_card = st.selectbox(
    "Has Credit Card",
    [0,1]
)

active_member = st.selectbox(
    "Is Active Member",
    [0,1]
)

salary = st.number_input("Estimated Salary")

# ==========================================
# PREDICT BUTTON
# ==========================================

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

        st.error(
            "Customer is likely to Exit"
        )

    else:

        st.success(
            "Customer is likely to Stay"
        )