import streamlit as st
import pandas as pd
import numpy as np
from model import LoanPredictor
import matplotlib.pyplot as plt
import seaborn as sns

# Configure the page
st.set_page_config(
    page_title="Loan Prediction Test System",
    layout="wide",
    page_icon="🏦"
)

# Initialize session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = LoanPredictor()
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False

# Title
st.title("🏦 Loan Prediction Test System")
st.markdown("### Test the loan prediction model with sample data or your own inputs")

# Sidebar
st.sidebar.title("🔧 Options")
test_option = st.sidebar.radio(
    "Choose test method:",
    ["🎯 Quick Test with Sample Data", "📊 Upload Your Dataset", "🔮 Manual Prediction Only"]
)

if test_option == "🎯 Quick Test with Sample Data":
    st.header("🎯 Quick Test with Sample Data")
    
    if st.button("🚀 Create Sample Dataset & Train Model", type="primary"):
        with st.spinner("Creating sample data and training model..."):
            # Create sample loan dataset
            np.random.seed(42)
            n_samples = 500
            
            # Generate sample data matching your CSV structure
            sample_data = {
                'Gender': np.random.choice(['Male', 'Female'], n_samples, p=[0.8, 0.2]),
                'Married': np.random.choice(['Yes', 'No'], n_samples, p=[0.65, 0.35]),
                'Dependents': np.random.choice(['0', '1', '2', '3+'], n_samples, p=[0.4, 0.25, 0.25, 0.1]),
                'Education': np.random.choice(['Graduate', 'Not Graduate'], n_samples, p=[0.8, 0.2]),
                'Self_Employed': np.random.choice(['Yes', 'No'], n_samples, p=[0.15, 0.85]),
                'ApplicantIncome': np.random.randint(1500, 12000, n_samples),
                'CoapplicantIncome': np.random.randint(0, 10000, n_samples),
                'LoanAmount': np.random.randint(50, 400, n_samples),  # In thousands
                'Loan_Amount_Term': np.random.choice([360, 180, 120, 240, 480], n_samples, p=[0.7, 0.1, 0.1, 0.05, 0.05]),
                'Credit_History': np.random.choice([1, 0], n_samples, p=[0.85, 0.15]),
                'Property_Area': np.random.choice(['Urban', 'Rural', 'Semiurban'], n_samples, p=[0.4, 0.3, 0.3])
            }
            
            # Create target variable (loan approval) with realistic logic
            df = pd.DataFrame(sample_data)
            loan_status = []
            
            for i in range(n_samples):
                score = 0
                # Income factor
                if df.loc[i, 'ApplicantIncome'] + df.loc[i, 'CoapplicantIncome'] > 8000:
                    score += 2
                elif df.loc[i, 'ApplicantIncome'] + df.loc[i, 'CoapplicantIncome'] > 5000:
                    score += 1
                
                # Credit history factor
                if df.loc[i, 'Credit_History'] == 1:
                    score += 3
                
                # Education factor
                if df.loc[i, 'Education'] == 'Graduate':
                    score += 1
                
                # Loan amount factor
                if df.loc[i, 'LoanAmount'] < 200:
                    score += 1
                
                # Property area factor
                if df.loc[i, 'Property_Area'] == 'Urban':
                    score += 1
                
                # Add some randomness
                score += np.random.choice([-1, 0, 1], p=[0.2, 0.6, 0.2])
                
                # Determine approval (Y/N) - matching your CSV format
                loan_status.append('Y' if score >= 4 else 'N')
            
            df['Loan_Status'] = loan_status
            
            # Verify Loan_Status column was added
            if 'Loan_Status' not in df.columns:
                st.error("❌ Failed to add Loan_Status column!")
                st.stop()
            
            # Show sample data
            st.success("✅ Sample dataset created!")
            st.write("### 📊 Sample Data Preview")
            st.write(f"**Columns in dataset:** {', '.join(df.columns)}")
            st.dataframe(df.head(10))
            
            # Display statistics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Records", len(df))
            with col2:
                approved_count = (df['Loan_Status'] == 'Y').sum() if 'Loan_Status' in df.columns else 0
                st.metric("Approved Loans", approved_count)
            with col3:
                rejected_count = (df['Loan_Status'] == 'N').sum() if 'Loan_Status' in df.columns else 0
                st.metric("Rejected Loans", rejected_count)
            with col4:
                if 'Loan_Status' in df.columns:
                    approval_rate = (df['Loan_Status'] == 'Y').mean()
                    st.metric("Approval Rate", f"{approval_rate:.1%}")
                else:
                    st.metric("Approval Rate", "N/A")
            
            # Train the model
            try:
                X = df.drop('Loan_Status', axis=1)
                y = df['Loan_Status']
                
                X_processed = st.session_state.predictor.preprocess_data(X)
                cv_mean, cv_std = st.session_state.predictor.train(X_processed, y)
                
                st.success("🎉 Model trained successfully!")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Cross-Validation Accuracy", f"{cv_mean:.2%}", f"±{cv_std:.2%}")
                with col2:
                    st.metric("Model Type", "Random Forest")
                
                # Feature importance
                st.write("### 🎯 Feature Importance")
                fig = st.session_state.predictor.plot_feature_importance()
                st.pyplot(fig)
                plt.close(fig)
                
                st.session_state.model_trained = True
                st.success("✅ Model is ready! You can now test predictions below.")
                
            except Exception as e:
                st.error(f"❌ Error during training: {str(e)}")

elif test_option == "📊 Upload Your Dataset":
    st.header("📊 Upload Your Dataset")
    
    uploaded_file = st.file_uploader("Upload your loan dataset (CSV file)", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success("✅ Dataset uploaded successfully!")
            
            # Display dataset info
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("### 📋 Dataset Preview")
                st.dataframe(df.head())
            
            with col2:
                st.write("### 📈 Dataset Statistics")
                st.metric("Records", len(df))
                st.metric("Features", len(df.columns) - 1)
                st.metric("Missing Values", df.isnull().sum().sum())
            
            if st.button("🎯 Train Model with Your Data", type="primary"):
                with st.spinner("Training model..."):
                    try:
                        if 'Loan_Status' not in df.columns:
                            st.error("❌ Dataset must contain 'Loan_Status' column")
                            st.stop()
                        
                        X = df.drop('Loan_Status', axis=1)
                        y = df['Loan_Status']
                        
                        X_processed = st.session_state.predictor.preprocess_data(X)
                        cv_mean, cv_std = st.session_state.predictor.train(X_processed, y)
                        
                        st.success("🎉 Model trained successfully!")
                        st.metric("Cross-Validation Accuracy", f"{cv_mean:.2%}", f"±{cv_std:.2%}")
                        
                        # Feature importance
                        fig = st.session_state.predictor.plot_feature_importance()
                        st.pyplot(fig)
                        plt.close(fig)
                        
                        st.session_state.model_trained = True
                        
                    except Exception as e:
                        st.error(f"❌ Error during training: {str(e)}")
        
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")

# Prediction Section (Available for all options)
st.markdown("---")
st.header("🔮 Test Loan Prediction")

if not st.session_state.model_trained and test_option != "🔮 Manual Prediction Only":
    st.warning("⚠️ Please train the model first using one of the options above!")
elif test_option == "🔮 Manual Prediction Only":
    st.info("ℹ️ Manual prediction mode - using a pre-configured model")
    # For manual prediction, we'll use a simple rule-based prediction
    manual_mode = True
else:
    manual_mode = False

# Prediction Form
with st.form("prediction_form"):
    st.write("### 📝 Enter Loan Application Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**👤 Personal Information**")
        gender = st.selectbox("Gender", ["Male", "Female"], key="gender")
        married = st.selectbox("Married", ["Yes", "No"], key="married")
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"], key="dependents")
        education = st.selectbox("Education", ["Graduate", "Not Graduate"], key="education")
        self_employed = st.selectbox("Self_Employed", ["No", "Yes"], key="self_employed")
        property_area = st.selectbox("Property_Area", ["Urban", "Rural", "Semiurban"], key="property_area")
        
        st.write("**📋 Testing (Optional)**")
        actual_loan_status = st.selectbox("Actual Loan_Status (for testing)", ["Select...", "Y", "N"], key="loan_status", help="If you know the actual outcome, select it to compare with prediction")
    
    with col2:
        st.write("**💰 Financial Information**")
        applicant_income = st.number_input("ApplicantIncome (Monthly)", min_value=0, value=5849, step=100, help="Enter monthly income in dollars")
        coapplicant_income = st.number_input("CoapplicantIncome (Monthly)", min_value=0, value=0, step=100, help="Enter co-applicant monthly income")
        loan_amount = st.number_input("LoanAmount (in thousands)", min_value=1, value=128, step=1, help="Loan amount in thousands (e.g., 128 = $128,000)")
        credit_history = st.selectbox("Credit_History", [1, 0], format_func=lambda x: "1 (Good Credit)" if x == 1 else "0 (Poor Credit)", index=0)
    
    # Predict button
    submitted = st.form_submit_button("🎯 Predict Loan Approval", type="primary")
    
    if submitted:
        # Display input summary
        st.write("### 📋 Application Summary")
        summary_fields = ["Gender", "Married", "Dependents", "Education", "Self_Employed", 
                         "ApplicantIncome", "CoapplicantIncome", "LoanAmount", 
                         "Credit_History", "Property_Area"]
        summary_values = [gender, married, dependents, education, self_employed,
                         f"${applicant_income:,}", f"${coapplicant_income:,}", f"${loan_amount}k",
                         f"{credit_history} ({'Good' if credit_history == 1 else 'Poor'})", property_area]
        
        # Add actual loan status if provided
        if actual_loan_status != "Select...":
            summary_fields.append("Actual Loan_Status")
            summary_values.append(f"{actual_loan_status} ({'Approved' if actual_loan_status == 'Y' else 'Rejected'})")
        
        summary_data = {
            "Field": summary_fields,
            "Value": summary_values
        }
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, use_container_width=True)
        
        # Make prediction
        if manual_mode:
            # Simple rule-based prediction for manual mode
            score = 0
            total_income = applicant_income + coapplicant_income
            
            # Income scoring
            if total_income >= 8000:
                score += 3
            elif total_income >= 5000:
                score += 2
            elif total_income >= 3000:
                score += 1
            
            # Credit history
            if credit_history == 1:
                score += 3
            
            # Education
            if education == "Graduate":
                score += 1
            
            # Loan to income ratio (assuming standard 360 month term)
            monthly_loan = loan_amount * 1000 / 360  # Convert to monthly payment estimate
            if monthly_loan / total_income <= 0.3:
                score += 2
            elif monthly_loan / total_income <= 0.5:
                score += 1
            
            # Property area
            if property_area == "Urban":
                score += 1
            
            prediction = 1 if score >= 6 else 0
            probability = min(0.95, max(0.05, score / 10))
            
        else:
            # Use trained model
            try:
                input_data = pd.DataFrame({
                    'Gender': [gender],
                    'Married': [married], 
                    'Dependents': [dependents],
                    'Education': [education],
                    'Self_Employed': [self_employed],
                    'ApplicantIncome': [applicant_income],
                    'CoapplicantIncome': [coapplicant_income],
                    'LoanAmount': [loan_amount],  # Already in thousands
                    'Loan_Amount_Term': [360],  # Default to 360 months
                    'Credit_History': [credit_history],
                    'Property_Area': [property_area]
                })
                
                input_processed = st.session_state.predictor.preprocess_data(input_data)
                prediction_result, probability_result = st.session_state.predictor.predict(input_processed)
                prediction = prediction_result[0]
                probability = probability_result[0][1]
                
            except Exception as e:
                st.error(f"❌ Error making prediction: {str(e)}")
                st.stop()
        
        # Display results
        st.write("### 🎯 Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            predicted_status = "Y" if prediction == 1 else "N"
            if prediction == 1:
                st.success("✅ **PREDICTED: LOAN APPROVED**")
                if actual_loan_status != "Select...":
                    if actual_loan_status == "Y":
                        st.success("🎯 **ACTUAL: APPROVED** - ✅ Correct Prediction!")
                        st.balloons()
                    else:
                        st.error("🎯 **ACTUAL: REJECTED** - ❌ Incorrect Prediction")
            else:
                st.error("❌ **PREDICTED: LOAN REJECTED**")
                if actual_loan_status != "Select...":
                    if actual_loan_status == "N":
                        st.success("🎯 **ACTUAL: REJECTED** - ✅ Correct Prediction!")
                    else:
                        st.error("🎯 **ACTUAL: APPROVED** - ❌ Incorrect Prediction")
        
        with col2:
            st.metric("Approval Probability", f"{probability:.1%}")
            if actual_loan_status != "Select...":
                # Show prediction accuracy
                is_correct = (predicted_status == actual_loan_status)
                accuracy_text = "✅ Correct" if is_correct else "❌ Incorrect"
                st.metric("Prediction Accuracy", accuracy_text)
        
        with col3:
            if probability >= 0.7:
                confidence = "🟢 High Confidence"
            elif probability >= 0.4:
                confidence = "🟡 Medium Confidence"
            else:
                confidence = "🔴 Low Confidence"
            st.info(confidence)
        
        # Recommendation
        st.write("### 💡 Recommendations")
        if prediction == 0:
            recommendations = []
            total_income = applicant_income + coapplicant_income
            
            if credit_history == 0:
                recommendations.append("🏦 Improve your credit history before reapplying")
            if total_income < 5000:
                recommendations.append("💰 Consider increasing your income or adding a co-applicant")
            if loan_amount / total_income > 10:
                recommendations.append("📉 Consider requesting a smaller loan amount")
            if education == "Not Graduate":
                recommendations.append("🎓 Educational qualifications can improve approval chances")
                
            for rec in recommendations:
                st.write(rec)
        else:
            st.success("🎉 Congratulations! Your application shows strong approval indicators.")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### ℹ️ About")
st.sidebar.info(
    "This loan prediction system uses machine learning to assess loan applications. "
    "The model considers multiple factors including income, credit history, education, and more."
)

if st.session_state.model_trained:
    st.sidebar.success("✅ Model: Trained and Ready")
else:
    st.sidebar.warning("⚠️ Model: Not Trained")