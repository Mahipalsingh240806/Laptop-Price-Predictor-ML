# Laptop-Price-Predictor-ML
A Machine Learning based Laptop Price Prediction Web Application built using Python, Flask, Scikit-Learn, Pandas, NumPy, and Random Forest Regressor.

# Laptop Price Predictor

A Machine Learning web application that predicts laptop prices based on specifications such as:

- Company
- Laptop Type
- Screen Size
- Screen Resolution
- CPU
- RAM
- Storage
- GPU
- Operating System
- Weight

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Random Forest Regressor
- Flask
- HTML
- CSS
- Joblib

## Features

- Data Cleaning and Preprocessing
- Label Encoding
- Exploratory Data Analysis (EDA)
- Machine Learning Model Training
- Model Serialization using Joblib
- Flask Web Interface
- Real-Time Price Prediction

## Project Structure

```text
Laptop-Price-Predictor-Flask/
│
├── app.py
├── model.pkl
├── company_encoder.pkl
├── typename_encoder.pkl
├── cpu_encoder.pkl
├── screen_encoder.pkl
├── memory_encoder.pkl
├── gpu_encoder.pkl
├── opsys_encoder.pkl
│
├── templates/
│   └── index.html
│
├── static/
│
├── laptop_data.csv
│
└── requirements.txt
