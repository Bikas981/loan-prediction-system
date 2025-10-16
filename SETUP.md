# Setup Guide for Loan Prediction System

## Prerequisites
- Python 3.10 or higher
- Git (for cloning the repository)

## Step-by-Step Setup

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/loan-prediction-system.git
cd loan-prediction-system
```

### 2. Create Virtual Environment
```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application

#### Option A: Streamlit (Recommended)
```bash
streamlit run loan_test_app.py
```
Access at: http://localhost:8501

#### Option B: Flask Web App
```bash
python flask_app.py
```
Access at: http://localhost:8888

### 5. Test the Application

1. **Quick Test**: Use the sample data generation feature
2. **Upload Data**: Use your own CSV file with the required format
3. **Make Predictions**: Test individual loan applications

## Troubleshooting

### Common Issues:

1. **Module not found**: Make sure virtual environment is activated
2. **Port already in use**: Try different ports by modifying the code
3. **CSV format error**: Ensure your CSV has all required columns

### Getting Help:
- Check the Issues page on GitHub
- Review the README.md for detailed information
- Ensure all dependencies are correctly installed