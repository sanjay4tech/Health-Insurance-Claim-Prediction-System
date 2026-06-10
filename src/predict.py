import os
import argparse
import pandas as pd
import numpy as np
import joblib

# Import custom preprocessor to ensure it's registered in the python session
from preprocess import InsurancePreprocessor
from utils import load_artifact

def predict_charges(age, sex, bmi, children, smoker, region, 
                    preprocessor_path="models/preprocessor.joblib", 
                    model_path="models/best_model.joblib"):
    """
    Predicts medical insurance charges based on user attributes.
    
    Parameters:
    - age (int/float): Age of the primary beneficiary.
    - sex (str): Gender of the beneficiary ('male' or 'female').
    - bmi (float): Body mass index.
    - children (int): Number of children covered by health insurance.
    - smoker (str): Smoking status ('yes' or 'no').
    - region (str): Beneficiary's residential area ('northeast', 'northwest', 'southeast', 'southwest').
    - preprocessor_path (str): Path to the saved preprocessor object.
    - model_path (str): Path to the saved model payload object.
    
    Returns:
    - float: Predicted insurance charge in USD.
    """
    # Create single-row DataFrame
    input_data = pd.DataFrame([{
        'age': age,
        'sex': sex,
        'bmi': bmi,
        'children': children,
        'smoker': smoker,
        'region': region
    }])
    
    # Load artifacts
    if not os.path.exists(preprocessor_path):
        raise FileNotFoundError(f"Preprocessor not found at {preprocessor_path}. Did you run training?")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Did you run training?")
        
    preprocessor = load_artifact(preprocessor_path)
    model_payload = load_artifact(model_path)
    
    model = model_payload['model']
    target_scale = model_payload.get('target_scale', 'original')
    
    # Preprocess
    input_processed = preprocessor.transform(input_data)
    
    # Predict
    pred = model.predict(input_processed)[0]
    
    # Inverse transform target if trained on log scale
    if target_scale == 'log1p':
        pred = np.expm1(pred)
        
    return float(pred)

def main():
    parser = argparse.ArgumentParser(description="Health Insurance Claim Prediction System - CLI")
    parser.add_argument("--age", type=int, required=True, help="Age of the beneficiary")
    parser.add_argument("--sex", type=str, required=True, choices=["male", "female"], help="Gender of the beneficiary")
    parser.add_argument("--bmi", type=float, required=True, help="Body Mass Index (BMI)")
    parser.add_argument("--children", type=int, required=True, help="Number of children")
    parser.add_argument("--smoker", type=str, required=True, choices=["yes", "no"], help="Smoking status")
    parser.add_argument("--region", type=str, required=True, 
                        choices=["northeast", "northwest", "southeast", "southwest"], 
                        help="Residential region")
    
    args = parser.parse_args()
    
    try:
        charge = predict_charges(
            age=args.age,
            sex=args.sex,
            bmi=args.bmi,
            children=args.children,
            smoker=args.smoker,
            region=args.region
        )
        print(f"\nPredicted Medical Insurance Cost: ${charge:,.2f}")
    except Exception as e:
        print(f"Error during prediction: {e}")

if __name__ == "__main__":
    main()
