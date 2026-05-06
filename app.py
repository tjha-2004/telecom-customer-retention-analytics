import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt


# Load trained model
model = pickle.load(open("Model.sav", "rb"))


# Page settings
st.set_page_config(
    page_title="Telecom Customer Retention Analytics System",
    page_icon="📞",
    layout="wide"
)


# App title
st.title("Telecom Customer Retention Analytics System")

st.markdown("""
### Project Overview
This web application helps telecom companies identify customers who are at risk of churn.  
By entering customer service and billing details, the system predicts whether a customer is likely to leave the company.

The app also provides churn probability, risk level, business recommendations, feature importance, and model comparison.
""")

col_a, col_b, col_c = st.columns(3)

with col_a:
    st.markdown("**Final Model**")
    st.markdown("### Gradient Boosting")

with col_b:
    st.markdown("**Model Accuracy**")
    st.markdown("### 96.37%")

with col_c:
    st.markdown("**Use Case**")
    st.markdown("### Churn Prediction")

st.info("""
How to use this app:
1. Enter customer details from the sidebar.
2. Click the Predict Churn button.
3. View the churn prediction, probability, risk level, and recommended action.
""")

# Sidebar input section
st.sidebar.header("Enter Customer Details")

dependents = st.sidebar.selectbox("Dependents", ["No", "Yes"])

tenure = st.sidebar.slider(
    "Tenure in months",
    min_value=0,
    max_value=72,
    value=12
)

online_security = st.sidebar.selectbox(
    "Online Security",
    ["No", "No internet service", "Yes"]
)

online_backup = st.sidebar.selectbox(
    "Online Backup",
    ["No", "No internet service", "Yes"]
)

device_protection = st.sidebar.selectbox(
    "Device Protection",
    ["No", "No internet service", "Yes"]
)

tech_support = st.sidebar.selectbox(
    "Tech Support",
    ["No", "No internet service", "Yes"]
)

contract = st.sidebar.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"]
)

paperless_billing = st.sidebar.selectbox(
    "Paperless Billing",
    ["No", "Yes"]
)

monthly_charges = st.sidebar.number_input(
    "Monthly Charges",
    min_value=0.0,
    max_value=200.0,
    value=70.0
)

total_charges = st.sidebar.number_input(
    "Total Charges",
    min_value=0.0,
    max_value=10000.0,
    value=1500.0
)


# Encoding values
# These numbers convert user text input into model input
dependents_map = {
    "No": 0,
    "Yes": 1
}

service_map = {
    "No": 0,
    "No internet service": 1,
    "Yes": 2
}

contract_map = {
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2
}

paperless_billing_map = {
    "No": 0,
    "Yes": 1
}


# Convert input into dataframe
# Feature order should match the model training order
input_data = pd.DataFrame({
    "Dependents": [dependents_map[dependents]],
    "tenure": [tenure],
    "OnlineSecurity": [service_map[online_security]],
    "OnlineBackup": [service_map[online_backup]],
    "DeviceProtection": [service_map[device_protection]],
    "TechSupport": [service_map[tech_support]],
    "Contract": [contract_map[contract]],
    "PaperlessBilling": [paperless_billing_map[paperless_billing]],
    "MonthlyCharges": [monthly_charges],
    "TotalCharges": [total_charges]
})



# Show customer details in user-friendly format
st.subheader("Customer Profile Summary")

summary_col1, summary_col2 = st.columns(2)

with summary_col1:
    st.write(f"**Dependents:** {dependents}")
    st.write(f"**Tenure:** {tenure} months")
    st.write(f"**Online Security:** {online_security}")
    st.write(f"**Online Backup:** {online_backup}")
    st.write(f"**Device Protection:** {device_protection}")

with summary_col2:
    st.write(f"**Tech Support:** {tech_support}")
    st.write(f"**Contract Type:** {contract}")
    st.write(f"**Paperless Billing:** {paperless_billing}")
    st.write(f"**Monthly Charges:** ₹{monthly_charges}")
    st.write(f"**Total Charges:** ₹{total_charges}")

st.markdown("---")


# Prediction section
st.subheader("🔍 Prediction Result")

if st.button("Predict Churn"):
    prediction = model.predict(input_data.values)[0]
    probability = model.predict_proba(input_data.values)[0]

    churn_probability = probability[1] * 100

    col1, col2, col3 = st.columns(3)

    with col1:
        if prediction == 1:
            st.error("Customer is likely to churn")
        else:
            st.success("Customer is not likely to churn")

    with col2:
        st.metric("Churn Probability", f"{churn_probability:.2f}%")

    with col3:
        if churn_probability < 40:
            st.success("Low Risk")
        elif churn_probability < 70:
            st.warning("Medium Risk")
        else:
            st.error("High Risk")

    st.progress(int(churn_probability))

    st.subheader("Recommended Business Action")

    if churn_probability >= 70:
        st.write("""
        This customer has a high chance of churn.

        Recommended actions:
        - Offer discount or loyalty benefit
        - Suggest longer-term contract
        - Provide better tech support
        - Promote online security or backup services
        """)
    elif churn_probability >= 40:
        st.write("""
        This customer has a medium churn risk.

        Recommended actions:
        - Monitor customer satisfaction
        - Offer personalized service plans
        - Improve engagement through support calls or offers
        """)
    else:
        st.write("""
        This customer has a low churn risk.

        Recommended actions:
        - Continue regular engagement
        - Maintain service quality
        - Offer loyalty rewards
        """)


# Feature importance chart
st.markdown("---")
st.subheader("📊 Feature Importance of Final Model")

feature_names = [
    "Dependents",
    "tenure",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "Contract",
    "PaperlessBilling",
    "MonthlyCharges",
    "TotalCharges"
]

feature_importance = model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": feature_importance
}).sort_values(by="Importance", ascending=True)

fig, ax = plt.subplots(figsize=(7, 3.5))

ax.barh(importance_df["Feature"], importance_df["Importance"])

ax.set_xlabel("Importance", fontsize=9)
ax.set_ylabel("Feature", fontsize=9)
ax.set_title("Feature Importance", fontsize=11)

ax.tick_params(axis="x", labelsize=8)
ax.tick_params(axis="y", labelsize=8)

plt.tight_layout()

st.pyplot(fig, use_container_width=False)


# Model comparison chart
st.markdown("---")
st.subheader("📈 Model Performance Comparison")

model_comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting"
    ],
    "Accuracy": [
        90.39,
        92.74,
        93.70,
        96.37
    ]
})

st.dataframe(model_comparison)

fig2, ax2 = plt.subplots(figsize=(7, 4))

ax2.bar(model_comparison["Model"], model_comparison["Accuracy"])

ax2.set_xlabel("Model", fontsize=9)
ax2.set_ylabel("Accuracy (%)", fontsize=9)
ax2.set_title("Model Accuracy Comparison", fontsize=11)

ax2.set_ylim(85, 100)

ax2.tick_params(axis="x", labelsize=8)
ax2.tick_params(axis="y", labelsize=8)

plt.xticks(rotation=15)

for i, value in enumerate(model_comparison["Accuracy"]):
    ax2.text(i, value + 0.3, f"{value:.2f}%", ha="center", fontsize=8)

plt.tight_layout()

st.pyplot(fig2, use_container_width=False)


# Footer
st.markdown("---")
st.success("""
Final Model Used: Tuned Gradient Boosting Classifier

This model was selected because it achieved the highest accuracy compared to Logistic Regression, Decision Tree, and Random Forest models.
""")