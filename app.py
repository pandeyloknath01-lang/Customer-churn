import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

# Load the pre-trained scaler and model
with open('scaler.pkl', 'rb') as f:
    std = pickle.load(f)

with open('model.pkl', 'rb') as f:
    cls = pickle.load(f)

# Define the feature order
feature_order = ['credit_score', 'country', 'gender', 'age', 'tenure', 'balance', 'products_number', 'credit_card', 'active_member', 'estimated_salary']

# Streamlit app title and description
st.title("Bank Customer Churn Prediction")
st.write("Enter the customer's details to predict churn probability.")

# Create input fields for customer data
credit_score = st.number_input("Credit Score", min_value=0, max_value=1000, value=650)
country = st.selectbox("Country", options=[0, 1, 2], format_func=lambda x: ['France', 'Germany', 'Spain'][x]) # 0: France, 1: Germany, 2: Spain
gender = st.selectbox("Gender", options=[0, 1], format_func=lambda x: ['Female', 'Male'][x]) # 0: Female, 1: Male
age = st.number_input("Age", min_value=18, max_value=100, value=40)
tenure = st.number_input("Tenure (years)", min_value=0, max_value=10, value=5)
balance = st.number_input("Balance", min_value=0.0, value=50000.0)
products_number = st.number_input("Number of Products", min_value=1, max_value=4, value=1)
credit_card = st.selectbox("Has Credit Card", options=[0, 1], format_func=lambda x: ['No', 'Yes'][x]) # 0: No, 1: Yes
active_member = st.selectbox("Is Active Member", options=[0, 1], format_func=lambda x: ['No', 'Yes'][x]) # 0: No, 1: Yes
estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=60000.0)

# Create a dictionary from user input
new_customer_data_dict = {
    'credit_score': credit_score,
    'country': country,
    'gender': gender,
    'age': age,
    'tenure': tenure,
    'balance': balance,
    'products_number': products_number,
    'credit_card': credit_card,
    'active_member': active_member,
    'estimated_salary': estimated_salary
}

# Convert dictionary to DataFrame and reorder columns
new_customer_data = pd.DataFrame([new_customer_data_dict])
new_customer_data = new_customer_data[feature_order]

# Scale the input data
new_customer_scaled = std.transform(new_customer_data)

# Prediction button
if st.button("Predict Churn Probability"):
    # Predict churn probability
    churn_probability = cls.predict_proba(new_customer_scaled)[:, 1]

    # Display the prediction
    st.write(f"Churn probability for the customer: {churn_probability[0]:.4f}")

    # Interpretation
    if churn_probability[0] > 0.5:
        st.write("This customer has a high probability of churning.")
    else:
        st.write("This customer has a low probability of churning.")
