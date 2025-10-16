from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
import pandas as pd
import numpy as np
from model import LoanPredictor
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = 'loan_prediction_secret_key'

# Initialize the model
predictor = LoanPredictor()
model_trained = False

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'csv'}

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    return render_template('index.html', model_trained=model_trained)

@app.route('/upload', methods=['POST'])
def upload_file():
    global model_trained, predictor
    if 'file' not in request.files:
        flash('No file part')
        return redirect(request.url)
    file = request.files['file']
    if file.filename == '':
        flash('No selected file')
        return redirect(request.url)
    if file and allowed_file(file.filename):
        try:
            # Read the CSV file
            df = pd.read_csv(file)
            
            # Prepare data for training
            X = df.drop('Loan_Status', axis=1)
            y = df['Loan_Status']
            
            # Preprocess and train
            X = predictor.preprocess_data(X)
            cv_mean, cv_std = predictor.train(X, y)
            
            model_trained = True
            
            flash(f'Model trained successfully! Cross-validation accuracy: {cv_mean:.2%} (±{cv_std:.2%})')
            return redirect(url_for('home'))
            
        except Exception as e:
            flash(f'Error during training: {str(e)}')
            return redirect(url_for('home'))
    
    flash('Invalid file type')
    return redirect(url_for('home'))

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        if not model_trained:
            flash('Please train the model first!')
            return redirect(url_for('home'))
        
        try:
            # Get form data
            input_data = pd.DataFrame({
                'Gender': [request.form.get('gender')],
                'Married': [request.form.get('married')],
                'Dependents': [request.form.get('dependents')],
                'Education': [request.form.get('education')],
                'Self_Employed': [request.form.get('self_employed')],
                'ApplicantIncome': [float(request.form.get('applicant_income'))],
                'CoapplicantIncome': [float(request.form.get('coapplicant_income'))],
                'LoanAmount': [float(request.form.get('loan_amount'))],
                'Loan_Amount_Term': [float(request.form.get('loan_term'))],
                'Credit_History': [float(request.form.get('credit_history'))],
                'Property_Area': [request.form.get('property_area')]
            })
            
            # Preprocess and predict
            input_processed = predictor.preprocess_data(input_data)
            prediction, probability = predictor.predict(input_processed)
            
            return render_template(
                'predict.html',
                prediction=bool(prediction[0]),
                probability=probability[0][1],
                model_trained=model_trained
            )
            
        except Exception as e:
            flash(f'Error during prediction: {str(e)}')
            return redirect(url_for('predict'))
    
    return render_template('predict.html', model_trained=model_trained)

@app.route('/visualizations')
def visualizations():
    if not model_trained:
        flash('Please train the model first!')
        return redirect(url_for('home'))
    return render_template('visualizations.html', model_trained=model_trained)

if __name__ == '__main__':
    print("Starting Flask application on http://localhost:8888")
    app.run(host='127.0.0.1', port=8888, debug=True)