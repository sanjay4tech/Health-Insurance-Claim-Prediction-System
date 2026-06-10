import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler

class InsurancePreprocessor(BaseEstimator, TransformerMixin):
    """
    A custom scikit-learn compatible preprocessor for the Medical Cost Personal Dataset.
    Handles missing values, encodes categorical variables, caps outliers, creates interaction
    features, bins BMI, and scales numerical columns.
    """
    def __init__(self, bmi_cap=49.0):
        self.bmi_cap = bmi_cap
        self.one_hot_encoder_region = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        self.scaler = StandardScaler()
        self.medians = {}
        self.modes = {}
        self.feature_names_ = None
        
    def fit(self, X, y=None):
        X = X.copy()
        
        # Calculate and store imputation values from the training split only
        for col in ['age', 'bmi', 'children']:
            self.medians[col] = float(X[col].median())
        for col in ['sex', 'smoker', 'region']:
            self.modes[col] = X[col].mode()[0]
            
        # Fit region encoder on imputed region
        region_imputed = X['region'].fillna(self.modes['region']).to_frame()
        self.one_hot_encoder_region.fit(region_imputed)
        
        # Engineer features to learn scaling parameters
        X_temp = self._engineer_features(X)
        
        # Fit standard scaler on continuous numerical columns
        numeric_cols = ['age', 'bmi', 'children', 'smoker_bmi', 'age_smoker']
        self.scaler.fit(X_temp[numeric_cols])
        
        # Capture resulting feature names
        self.feature_names_ = X_temp.columns.tolist()
        return self
        
    def _engineer_features(self, X):
        X_out = pd.DataFrame(index=X.index)
        
        # Impute missing values
        age_clean = X['age'].fillna(self.medians['age']).astype(float)
        bmi_clean = X['bmi'].fillna(self.medians['bmi']).astype(float)
        children_clean = X['children'].fillna(self.medians['children']).astype(float)
        
        sex_clean = X['sex'].fillna(self.modes['sex'])
        smoker_clean = X['smoker'].fillna(self.modes['smoker'])
        region_clean = X['region'].fillna(self.modes['region'])
        
        # Handle outliers in BMI by capping at bmi_cap
        if self.bmi_cap is not None:
            bmi_clean = bmi_clean.clip(upper=self.bmi_cap)
            
        # Assign clean numerical columns
        X_out['age'] = age_clean
        X_out['bmi'] = bmi_clean
        X_out['children'] = children_clean
        
        # Encoded gender: sex -> 1 for male, 0 for female
        X_out['sex_male'] = sex_clean.map({'male': 1, 'female': 0}).fillna(0).astype(float)
        
        # Encoded smoker: smoker -> 1 for yes, 0 for no (Binary encoding)
        X_out['smoker_yes'] = smoker_clean.map({'yes': 1, 'no': 0}).fillna(0).astype(float)
        
        # Interaction features
        X_out['smoker_bmi'] = X_out['smoker_yes'] * X_out['bmi']
        X_out['age_smoker'] = X_out['age'] * X_out['smoker_yes']
        
        # BMI categories: underweight (<18.5), normal (18.5-24.9), overweight (25-29.9), obese (>=30)
        def get_bmi_cat(bmi_val):
            if bmi_val < 18.5: return 'underweight'
            elif bmi_val < 25.0: return 'normal'
            elif bmi_val < 30.0: return 'overweight'
            else: return 'obese'
            
        bmi_category = bmi_clean.apply(get_bmi_cat)
        X_out['bmi_underweight'] = (bmi_category == 'underweight').astype(float)
        X_out['bmi_normal'] = (bmi_category == 'normal').astype(float)
        X_out['bmi_overweight'] = (bmi_category == 'overweight').astype(float)
        X_out['bmi_obese'] = (bmi_category == 'obese').astype(float)
        
        # One-hot encode region columns
        region_encoded = self.one_hot_encoder_region.transform(region_clean.to_frame())
        region_cols = [f"region_{cat}" for cat in self.one_hot_encoder_region.categories_[0]]
        region_df = pd.DataFrame(region_encoded, columns=region_cols, index=X.index)
        
        # Concatenate region dummy columns
        X_out = pd.concat([X_out, region_df], axis=1)
        
        return X_out
        
    def transform(self, X):
        X = X.copy()
        X_eng = self._engineer_features(X)
        
        # Scale continuous features using the scaler fitted on training data
        numeric_cols = ['age', 'bmi', 'children', 'smoker_bmi', 'age_smoker']
        X_eng[numeric_cols] = self.scaler.transform(X_eng[numeric_cols])
        
        return X_eng

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_
