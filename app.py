import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from model import LoanPredictor

# Set page config
st.set_page_config(page_title="Loan Prediction App", layout="wide")

# Initialize session state variables
if 'predictor' not in st.session_state:
    st.session_state.predictor = LoanPredictor()
if 'trained' not in st.session_state:
    st.session_state.trained = False

# Title and description
st.title("Loan Prediction System")
st.markdown("""
This application helps predict loan approval based on various applicant features.
Upload your dataset, train the model, and make predictions!
""")

# Sidebar
with st.sidebar:
    st.header("Navigation")
    page = st.radio("Go to", ["Training", "Prediction", "Visualizations"])

# Training page
if page == "Training":
    st.header("Model Training")
    
    # File upload
    uploaded_file = st.file_uploader("Upload your loan dataset (CSV)", type="csv")
    
    if uploaded_file is not None:
        # Load and display data
        df = pd.read_csv(uploaded_file)
        st.subheader("Dataset Preview")
        st.dataframe(df.head())
        
        # Data info
        st.subheader("Dataset Information")
        col1, col2 = st.columns(2)
        with col1:
            st.write("Dataset Shape:", df.shape)
        with col2:
            st.write("Missing Values:", df.isnull().sum().sum())
        
        # Training
        if st.button("Train Model"):
            try:
                # Prepare data
                X = df.drop('Loan_Status', axis=1)
                y = df['Loan_Status']
                
                # Preprocess and train
                X = st.session_state.predictor.preprocess_data(X)
                cv_mean, cv_std = st.session_state.predictor.train(X, y)
                
                # Display results
                st.success(f"Model trained successfully!")
                st.metric("5-Fold Cross-Validation Accuracy", 
                         f"{cv_mean:.2%}", 
                         f"±{cv_std:.2%}")
                
                st.session_state.trained = True
                
                # Show feature importance
                st.subheader("Feature Importance")
                fig = st.session_state.predictor.plot_feature_importance()
                st.pyplot(fig)
                
            except Exception as e:
                st.error(f"Error during training: {str(e)}")

# Prediction page
elif page == "Prediction":
    st.header("Loan Prediction")
    
    if not st.session_state.trained:
        st.warning("Please train the model first!")
    else:
        # Create input form
        col1, col2 = st.columns(2)
        
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Married", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
            
        with col2:
            self_employed = st.selectbox("Self Employed", ["Yes", "No"])
            applicant_income = st.number_input("Applicant Income", min_value=0)
            coapplicant_income = st.number_input("Coapplicant Income", min_value=0)
            loan_amount = st.number_input("Loan Amount", min_value=0)
            
        col3, col4 = st.columns(2)
        
        with col3:
            loan_term = st.selectbox("Loan Term (months)", [360, 180, 120, 60, 36])
            credit_history = st.selectbox("Credit History", [1, 0])
            
        with col4:
            property_area = st.selectbox("Property Area", ["Urban", "Rural", "Semiurban"])
        
        if st.button("Predict"):
            # Create a dataframe from input
            input_data = pd.DataFrame({
                'Gender': [gender],
                'Married': [married],
                'Dependents': [dependents],
                'Education': [education],
                'Self_Employed': [self_employed],
                'ApplicantIncome': [applicant_income],
                'CoapplicantIncome': [coapplicant_income],
                'LoanAmount': [loan_amount],
                'Loan_Amount_Term': [loan_term],
                'Credit_History': [credit_history],
                'Property_Area': [property_area]
            })
            
            # Preprocess and predict
            input_processed = st.session_state.predictor.preprocess_data(input_data)
            prediction, probability = st.session_state.predictor.predict(input_processed)
            
            # Show prediction
            col1, col2 = st.columns(2)
            with col1:
                if prediction[0] == 1:
                    st.success("Loan Approved ✅")
                else:
                    st.error("Loan Not Approved ❌")
            with col2:
                st.metric("Approval Probability", f"{probability[0][1]:.2%}")

# Visualizations page
else:
    st.header("Data Visualizations")
    
    if not st.session_state.trained:
        st.warning("Please train the model first!")
    else:
        # Add various plots here
        st.subheader("Model Performance Visualizations")
        
        # Example visualizations (these will work after training)
        col1, col2 = st.columns(2)
        
        with col1:
            # ROC Curve
            st.write("ROC Curve")
            if hasattr(st.session_state, 'last_test_data'):
                fig = st.session_state.predictor.plot_roc_curve(
                    st.session_state.last_test_data['y_true'],
                    st.session_state.last_test_data['y_prob']
                )
                st.pyplot(fig)
        
        with col2:
            # Confusion Matrix
            st.write("Confusion Matrix")
            if hasattr(st.session_state, 'last_test_data'):
                fig = st.session_state.predictor.plot_confusion_matrix(
                    st.session_state.last_test_data['y_true'],
                    st.session_state.last_test_data['y_pred']
                )
                st.pyplot(fig)