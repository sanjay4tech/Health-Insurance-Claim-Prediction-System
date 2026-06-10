import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

# Import custom modules
from preprocess import InsurancePreprocessor
from utils import setup_logger, save_artifact

def train_and_evaluate():
    logger = setup_logger(log_file="logs/training.log")
    logger.info("Starting model training and evaluation process.")
    
    # 1. Load Data
    data_path = "data/insurance.csv"
    if not os.path.exists(data_path):
        logger.error(f"Dataset not found at {data_path}!")
        return
        
    df = pd.read_csv(data_path)
    logger.info(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns.")
    
    # 2. Train-Test Split (using stratified split on smoker since smoker is a dominant factor)
    # If smoker counts are skewed, stratifying by smoker ensures representative distribution.
    X = df.drop(columns=['charges'])
    y = df['charges']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=df['smoker']
    )
    logger.info(f"Train set: {X_train.shape[0]} samples. Test set: {X_test.shape[0]} samples.")
    
    # 3. Fit and Apply Preprocessor
    preprocessor = InsurancePreprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    feature_names = preprocessor.get_feature_names_out()
    logger.info(f"Feature engineering completed. Engineered features: {feature_names}")
    
    # 4. Prepare targets (normal and log scale)
    y_train_log = np.log1p(y_train)
    
    # Define models
    models_dict = {
        'Linear Regression': LinearRegression(),
        'Ridge': Ridge(random_state=42),
        'Lasso': Lasso(random_state=42, max_iter=10000),
        'Random Forest': RandomForestRegressor(random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(random_state=42),
        'XGBoost': XGBRegressor(random_state=42, objective='reg:squarederror')
    }
    
    # Define hyperparameter grid for GridSearchCV
    param_grids = {
        'Linear Regression': {},
        'Ridge': {'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]},
        'Lasso': {'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]},
        'Random Forest': {
            'n_estimators': [100, 200],
            'max_depth': [4, 6, 8],
            'min_samples_split': [2, 5]
        },
        'Gradient Boosting': {
            'n_estimators': [100, 200],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 4, 5]
        },
        'XGBoost': {
            'n_estimators': [100, 200],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 4, 5]
        }
    }
    
    results = []
    trained_estimators = {}
    
    # Train and compare models on both Track A (Original Scale) and Track B (Log Scale)
    for model_name, model in models_dict.items():
        grid_search_params = param_grids[model_name]
        
        # Track A: Original target scale
        logger.info(f"Tuning {model_name} on original target scale...")
        grid_search_raw = GridSearchCV(
            estimator=model,
            param_grid=grid_search_params,
            cv=5,
            scoring='r2',
            n_jobs=-1
        )
        grid_search_raw.fit(X_train_processed, y_train)
        best_model_raw = grid_search_raw.best_estimator_
        
        # Track A Evaluation
        preds_raw = best_model_raw.predict(X_test_processed)
        r2_raw = r2_score(y_test, preds_raw)
        mae_raw = mean_absolute_error(y_test, preds_raw)
        rmse_raw = root_mean_squared_error(y_test, preds_raw)
        
        results.append({
            'Model': model_name,
            'Target Scale': 'Original',
            'Best Params': str(grid_search_raw.best_params_),
            'R2 Score': r2_raw,
            'MAE ($)': mae_raw,
            'RMSE ($)': rmse_raw
        })
        trained_estimators[(model_name, 'Original')] = best_model_raw
        
        # Track B: Log target scale
        logger.info(f"Tuning {model_name} on log target scale...")
        grid_search_log = GridSearchCV(
            estimator=model,
            param_grid=grid_search_params,
            cv=5,
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )
        grid_search_log.fit(X_train_processed, y_train_log)
        best_model_log = grid_search_log.best_estimator_
        
        # Track B Evaluation (must convert predictions back to original scale)
        preds_log = best_model_log.predict(X_test_processed)
        preds_exp = np.expm1(preds_log) # Invert log1p
        
        r2_log_scale = r2_score(y_test, preds_exp)
        mae_log_scale = mean_absolute_error(y_test, preds_exp)
        rmse_log_scale = root_mean_squared_error(y_test, preds_exp)
        
        results.append({
            'Model': model_name,
            'Target Scale': 'Log Transformed',
            'Best Params': str(grid_search_log.best_params_),
            'R2 Score': r2_log_scale,
            'MAE ($)': mae_log_scale,
            'RMSE ($)': rmse_log_scale
        })
        trained_estimators[(model_name, 'Log Transformed')] = best_model_log
        
    # 5. Display comparison
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by='R2 Score', ascending=False).reset_index(drop=True)
    
    print("\n" + "="*80)
    print("MODEL COMPARISON TABLE (Sorted by Test R2 Score)")
    print("="*80)
    print(results_df.to_string(index=False, formatters={
        'R2 Score': '{:,.4f}'.format,
        'MAE ($)': '{:,.2f}'.format,
        'RMSE ($)': '{:,.2f}'.format
    }))
    print("="*80 + "\n")
    
    # Save comparison report
    reports_dir = "reports"
    os.makedirs(reports_dir, exist_ok=True)
    results_df.to_csv(os.path.join(reports_dir, "model_comparison.csv"), index=False)
    
    # 6. Select and Save Best Model
    best_row = results_df.iloc[0]
    best_model_name = best_row['Model']
    best_target_scale = best_row['Target Scale']
    best_r2 = best_row['R2 Score']
    best_rmse = best_row['RMSE ($)']
    
    logger.info(f"Best Model Selected: {best_model_name} trained on {best_target_scale} scale.")
    logger.info(f"Metrics: R2 = {best_r2:.4f}, RMSE = ${best_rmse:.2f}")
    
    best_estimator = trained_estimators[(best_model_name, best_target_scale)]
    
    # Save Preprocessor and Model metadata
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    
    preprocessor_path = os.path.join(models_dir, "preprocessor.joblib")
    model_path = os.path.join(models_dir, "best_model.joblib")
    
    save_artifact(preprocessor, preprocessor_path)
    logger.info(f"Preprocessor saved to {preprocessor_path}")
    
    # Bundle model and its target scale config
    model_payload = {
        'model': best_estimator,
        'model_name': best_model_name,
        'target_scale': 'log1p' if best_target_scale == 'Log Transformed' else 'original',
        'r2': best_r2,
        'rmse': best_rmse,
        'feature_names': feature_names
    }
    save_artifact(model_payload, model_path)
    logger.info(f"Best model payload saved to {model_path}")
    
    print(f"Successfully trained models! Best model: {best_model_name} ({best_target_scale}) with R2={best_r2:.4f}")

if __name__ == "__main__":
    train_and_evaluate()
