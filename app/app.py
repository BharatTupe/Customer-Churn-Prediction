import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from joblib import load
import shap


rf_model = load("models/Random_forest.pkl")


tab1, tab2 = st.tabs(["Prediction", "Model Insights"])
preprocessor = rf_model.named_steps["preprocessor"]
rf_classifier = rf_model.named_steps["model"]

with tab1:

    st.title("Customer Churn Prediction App")

    st.write("Enter customer details to predict churn probability")

    gender = st.selectbox("Gender", ["Male","Female"])
    senior = st.selectbox("Senior Citizen", [0,1])
    partner = st.selectbox("Partner", ["Yes","No"])
    dependents = st.selectbox("Dependents", ["Yes","No"])

    tenure = st.slider("Tenure (months)",0,72)

    phoneservice = st.selectbox("Phone Service", ["Yes","No"])
    multiplelines = st.selectbox("Multiple Lines", ["Yes","No","No phone service"])

    internet = st.selectbox("Internet Service", ["DSL","Fiber optic","No"])

    onlinesecurity = st.selectbox("Online Security", ["Yes","No","No internet service"])
    onlinebackup = st.selectbox("Online Backup", ["Yes","No","No internet service"])
    deviceprotection = st.selectbox("Device Protection", ["Yes","No","No internet service"])
    techsupport = st.selectbox("Tech Support", ["Yes","No","No internet service"])

    streamingtv = st.selectbox("Streaming TV", ["Yes","No","No internet service"])
    streamingmovies = st.selectbox("Streaming Movies", ["Yes","No","No internet service"])

    contract = st.selectbox("Contract", ["Month-to-month","One year","Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes","No"])

    payment = st.selectbox(
        "Payment Method",
        ["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"]
    )

    monthly = st.number_input("Monthly Charges",0.0,200.0)
    total = st.number_input("Total Charges",0.0,10000.0)


    data = pd.DataFrame({
    "gender":[gender],
    "SeniorCitizen":[senior],
    "Partner":[partner],
    "Dependents":[dependents],
    "tenure":[tenure],
    "PhoneService":[phoneservice],
    "MultipleLines":[multiplelines],
    "InternetService":[internet],
    "OnlineSecurity":[onlinesecurity],
    "OnlineBackup":[onlinebackup],
    "DeviceProtection":[deviceprotection],
    "TechSupport":[techsupport],
    "StreamingTV":[streamingtv],
    "StreamingMovies":[streamingmovies],
    "Contract":[contract],
    "PaperlessBilling":[paperless],
    "PaymentMethod":[payment],
    "MonthlyCharges":[monthly],
    "TotalCharges":[total]
    })

    X_transformed = preprocessor.transform(data)
    feature_names = preprocessor.get_feature_names_out()
    X_transformed_df = pd.DataFrame(
        X_transformed,
        columns=feature_names
    )
    explainer = shap.TreeExplainer(rf_classifier)



    if st.button("Predict Churn"):

        prob = rf_model.predict_proba(data)[0][1]

        st.metric("Churn Probability", f"{prob*100:.1f}%")
        st.progress(float(prob))

        if prob > 0.6:
            st.error("High Risk Customer")
        elif prob > 0.3:
            st.warning("Medium Risk Customer")
        else:
            st.success("Low Risk Customer")
        st.write(f"Model Used: RandomForest")
        st.subheader("Prediction Explanation (SHAP)")

        X_transformed = preprocessor.transform(data)

        explainer = shap.Explainer(rf_classifier)
        shap_values = explainer(X_transformed_df)

        fig = plt.figure()

        shap.plots.waterfall(
            shap_values[0, :, 1],
            show=False
        )
        st.pyplot(fig)

with tab2:
    preprocessor = rf_model.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()

    rf_classifier = rf_model.named_steps["model"]
    feature_importance = rf_classifier.feature_importances_

    feat_imp = pd.DataFrame({
        "feature": feature_names,
        "importance": feature_importance
    }).sort_values("importance", ascending=False)

    top_features = feat_imp.head(15)
    fig, ax = plt.subplots(figsize=(10,6))
    ax.barh(top_features["feature"], top_features["importance"])
    ax.invert_yaxis()
    ax.set_title("Top Drivers of Customer Churn")
    st.pyplot(fig)

    st.subheader("SHAP Summary Plot")

    sample_data = pd.concat([data]*50, ignore_index=True)

    sample_data["tenure"] = np.random.randint(0, 72, size=50)
    sample_data["MonthlyCharges"] = np.random.uniform(20, 120, size=50)
    sample_data["TotalCharges"] = np.random.uniform(100, 5000, size=50)

    X_sample_transformed = preprocessor.transform(sample_data)
    feature_names = preprocessor.get_feature_names_out()

    X_sample_df = pd.DataFrame(
        X_sample_transformed,
        columns=feature_names
    )
    explainer = shap.Explainer(rf_classifier)
    shap_values = explainer(X_sample_df)

    fig = plt.figure()
    shap.plots.beeswarm(
        shap_values[:, :, 1],
        max_display=15,
        show=False
    )
    st.pyplot(fig)

    st.subheader("SHAP Feature Importance")

    fig = plt.figure()
    shap.plots.bar(
        shap_values[:, :, 1],
        max_display=15,
        show=False
    )
    st.pyplot(fig)

    st.title("📊 Customer Churn Prediction - Model Comparison")

    # Model Performance Data
    results = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Random Forest",
            "AdaBoost",
            "Gradient Boosting",
            "LightGBM",
            "XGBoost"
        ],
        "ROC-AUC": [0.771, 0.851, 0.849, 0.850, 0.844, 0.848],
        "F1 Score": [0.634, 0.638, 0.605, 0.597, 0.621, 0.633],
        "Precision": [0.518, 0.528, 0.662, 0.680, 0.511, 0.521],
        "Recall": [0.816, 0.806, 0.558, 0.533, 0.791, 0.806],
        "Accuracy": [0.749, 0.757, 0.807, 0.809, 0.743, 0.751]
    })

    # Display Table
    st.subheader("📈 Model Performance Comparison")

    st.dataframe(
        results.style.highlight_max(
            subset=["ROC-AUC", "F1 Score", "Precision", "Recall", "Accuracy"],
            axis=0
        ),
        width="stretch"
    )

    # Best Model Section
    st.subheader("🏆 Selected Model")

    st.success("""
    **Random Forest** was selected as the final model because it achieved:

    - Highest ROC-AUC Score (**0.851**)
    - Highest F1 Score (**0.638**)
    - Strong Recall (**0.806**)
    - Good overall balance between Precision and Recall

    These metrics indicate that Random Forest provides the best overall performance for identifying customers who are likely to churn.
    """)

    # Key Insights
    st.subheader("🔍 Key Insights")

    st.markdown("""
    ### Logistic Regression
    - Highest Recall (**81.6%**)
    - Effective at identifying churners
    - Highly interpretable model

    ### Random Forest
    - Best overall performance
    - Highest ROC-AUC and F1 Score
    - Strong balance between Precision and Recall

    ### AdaBoost
    - Good Precision
    - Lower Recall compared to other models
    - Misses more churners

    ### Gradient Boosting
    - Highest Accuracy and Precision
    - Lower Recall indicates more missed churners

    ### LightGBM
    - Competitive performance
    - High Recall and balanced predictions

    ### XGBoost
    - Strong overall performance
    - Similar Recall to Random Forest
    - Good candidate for further hyperparameter tuning
    """)

    # Business Impact
    st.subheader("💼 Business Impact")

    st.info("""
    Customer churn prediction helps organizations proactively identify customers
    who are likely to leave. By targeting these customers with retention campaigns,
    discounts, loyalty rewards, or personalized engagement strategies, businesses
    can reduce customer attrition and improve long-term revenue retention.
    """)

    # Final Conclusion
    st.subheader("📌 Final Conclusion")

    st.markdown("""
    After evaluating multiple machine learning models using ROC-AUC, F1 Score,
    Precision, Recall, and Accuracy, **Random Forest** was selected as the final model.

    **Why Random Forest?**

    - Highest ROC-AUC (**0.851**)
    - Highest F1 Score (**0.638**)
    - Strong Recall (**0.806**)
    - Reliable performance on imbalanced customer churn data

    This makes Random Forest the most suitable model for predicting customer churn
    and supporting business retention strategies.
    """)
    st.subheader("Business Insights")
    st.markdown("""
    ### Key Drivers of Customer Churn

    Based on the model analysis and feature importance results, several factors significantly influence customer churn:

    **1️⃣ Customer Tenure**
    - Customers with shorter tenure are much more likely to churn.
    - New customers have a higher probability of leaving compared to long-term subscribers.

    **2️⃣ Contract Type**
    - Customers on **month-to-month contracts** show the highest churn risk.
    - Long-term contracts such as **one-year or two-year agreements significantly reduce churn**.

    **3️⃣ Monthly Charges**
    - Higher monthly charges correlate with increased churn probability.
    - Customers paying more are more likely to switch providers if they perceive better value elsewhere.

    **4️⃣ Internet Service Type**
    - Customers using **fiber optic internet services** show relatively higher churn rates compared to DSL users.

    **5️⃣ Lack of Value-Added Services**
    - Customers without services like **online security, tech support, or device protection** are more likely to churn.

    ---

    ### Business Recommendations

    • Encourage **long-term contracts** through discounts or loyalty rewards.  
    • Offer **bundled services (security, tech support)** to increase customer retention.  
    • Provide **special retention offers for high-charge customers** to reduce churn risk.  
    • Focus retention campaigns on **new customers with low tenure**.
    """)