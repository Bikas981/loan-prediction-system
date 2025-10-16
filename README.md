# 🏦 Loan Prediction System

A comprehensive machine learning web application that predicts loan approval based on applicant information. Built with Python, Streamlit, and scikit-learn.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.22+-red.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Latest-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 🚀 Features

- **📊 Multiple Interface Options**: Flask web app and Streamlit dashboard
- **🤖 Machine Learning**: Random Forest classifier with 5-fold cross-validation
- **📈 Data Visualization**: Feature importance, ROC curves, confusion matrices
- **🔍 Interactive Testing**: Real-time predictions with accuracy comparison
- **📂 Sample Data Generation**: Built-in sample dataset for immediate testing
- **🎯 Model Evaluation**: Comprehensive performance metrics and visualizations

## 🛠️ Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/loan-prediction-system.git
   cd loan-prediction-system
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   # source venv/bin/activate  # On macOS/Linux
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage

### Option 1: Streamlit App (Recommended)
```bash
streamlit run loan_test_app.py
```
Then open http://localhost:8501 in your browser.

### Option 2: Flask Web App
```bash
python flask_app.py
```
Then open http://localhost:8888 in your browser.

## 📊 Dataset Format

Your CSV file should contain these columns:

| Column | Type | Description | Example Values |
|--------|------|-------------|----------------|
| `Loan_ID` | String | Unique identifier | LP001002, LP001003 |
| `Gender` | String | Applicant gender | Male, Female |
| `Married` | String | Marital status | Yes, No |
| `Dependents` | String | Number of dependents | 0, 1, 2, 3+ |
| `Education` | String | Education level | Graduate, Not Graduate |
| `Self_Employed` | String | Employment type | Yes, No |
| `ApplicantIncome` | Integer | Monthly income | 5849, 4583 |
| `CoapplicantIncome` | Integer | Co-applicant income | 0, 1508 |
| `LoanAmount` | Integer | Loan amount (thousands) | 128, 66 |
| `Loan_Amount_Term` | Integer | Loan term (months) | 360, 180, 120 |
| `Credit_History` | Integer | Credit history | 1 (Good), 0 (Poor) |
| `Property_Area` | String | Property location | Urban, Rural, Semiurban |
| `Loan_Status` | String | Approval status | Y (Approved), N (Rejected) |

## 🎯 How to Use

### 1. Quick Test with Sample Data
- Choose "🎯 Quick Test with Sample Data"
- Click "🚀 Create Sample Dataset & Train Model"
- Use the prediction form to test different scenarios

### 2. Upload Your Dataset
- Choose "📊 Upload Your Dataset"
- Upload your CSV file
- Train the model with your real data

### 3. Manual Prediction
- Choose "🔮 Manual Prediction Only"
- Use rule-based predictions without training

## 🧠 Model Details

- **Algorithm**: Random Forest Classifier
- **Preprocessing**: 
  - Automatic missing value imputation
  - Label encoding for categorical variables
  - Feature scaling with StandardScaler
- **Validation**: 5-fold cross-validation
- **Features**: All columns except Loan_ID and Loan_Status

## 📈 Visualizations

- **Feature Importance**: Shows which factors most influence loan approval
- **ROC Curve**: Model performance visualization
- **Confusion Matrix**: Prediction accuracy breakdown
- **Cross-validation Results**: Model stability assessment

## 🗂️ Project Structure

```
loan-prediction-system/
│
├── 📄 loan_test_app.py          # Main Streamlit application
├── 🌐 flask_app.py              # Flask web application
├── 🤖 model.py                  # Machine learning model class
├── 📊 loan_prediction.csv       # Sample dataset
├── 📋 requirements.txt          # Python dependencies
├── 🔧 run_app.bat              # Windows batch file to run app
│
├── 📁 templates/               # Flask HTML templates
│   ├── index.html
│   ├── predict.html
│   └── visualizations.html
│
├── 📁 static/                  # CSS and static files
│   └── style.css
│
└── 📁 venv/                    # Virtual environment (not in repo)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Commit your changes: `git commit -am 'Add some feature'`
4. Push to the branch: `git push origin feature-name`
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Dataset inspiration from various loan prediction competitions
- Built with love using Python, Streamlit, and scikit-learn
- Thanks to the open-source community for amazing tools

## 🐛 Issues & Support

If you encounter any issues or have questions:
1. Check the [Issues](https://github.com/yourusername/loan-prediction-system/issues) page
2. Create a new issue if your problem isn't already reported
3. Provide detailed information about your problem

## 📊 Sample Screenshots

*Add screenshots of your application here*

---
⭐ **Star this repository if it helped you!** ⭐