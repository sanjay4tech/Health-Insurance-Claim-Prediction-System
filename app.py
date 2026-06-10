import os
import sys
import streamlit as st
import pandas as pd
import numpy as np

# Ensure src/ folder is in sys.path to allow absolute imports from predict
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

try:
    from predict import predict_charges
    from utils import load_artifact
    ARTIFACTS_AVAILABLE = True
except Exception as e:
    ARTIFACTS_AVAILABLE = False
    IMPORT_ERROR = str(e)

# Set Page Config
st.set_page_config(
    page_title="Health Insurance Claim Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    /* Font family overrides */
    html, body, [class*="css"], .stMarkdown {
        font-family: 'Outfit', sans-serif !important;
    }
    
    /* Premium Header */
    .main-header {
        background: linear-gradient(135deg, #6366F1 0%, #06B6D4 100%);
        padding: 2.5rem;
        border-radius: 16px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(99, 102, 241, 0.4);
    }
    .main-header h1 {
        color: white !important;
        font-weight: 700 !important;
        margin-bottom: 0.5rem !important;
        font-size: 2.8rem !important;
        border: none !important;
    }
    .main-header p {
        font-weight: 300 !important;
        opacity: 0.95 !important;
        font-size: 1.2rem !important;
        margin: 0 !important;
    }
    
    /* Result Section */
    .result-card {
        background: radial-gradient(circle at top left, #1E293B, #0F172A);
        border: 1px solid #334155;
        border-left: 8px solid #10B981;
        padding: 2.2rem;
        border-radius: 16px;
        margin-top: 1.5rem;
        box-shadow: 0 15px 30px -10px rgba(0, 0, 0, 0.3);
        color: #F8FAFC;
        transition: transform 0.3s ease;
    }
    .result-card:hover {
        transform: translateY(-2px);
    }
    .result-value {
        font-size: 3rem;
        font-weight: 700;
        color: #10B981;
        margin-bottom: 0.5rem;
    }
    
    /* Alert cards */
    .warning-card {
        background-color: #451A03;
        border: 1px solid #78350F;
        border-left: 8px solid #F59E0B;
        padding: 1.2rem;
        border-radius: 12px;
        margin-top: 1.2rem;
        color: #FDE68A;
    }
    .danger-card {
        background-color: #7F1D1D;
        border: 1px solid #991B1B;
        border-left: 8px solid #EF4444;
        padding: 1.2rem;
        border-radius: 12px;
        margin-top: 1.2rem;
        color: #FCA5A5;
    }
    .success-card {
        background-color: #064E3B;
        border: 1px solid #065F46;
        border-left: 8px solid #10B981;
        padding: 1.2rem;
        border-radius: 12px;
        margin-top: 1.2rem;
        color: #A7F3D0;
    }
    
    /* Card design for metrics */
    .metric-box {
        background: #1E293B;
        border: 1px solid #334155;
        padding: 1.2rem;
        border-radius: 12px;
        text-align: center;
        color: #E2E8F0;
        margin-bottom: 1rem;
    }
    .metric-title {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 0.3rem;
    }
    .metric-val {
        font-size: 1.4rem;
        font-weight: 600;
        color: #F1F5F9;
    }
</style>
""", unsafe_allow_html=True)

# Dashboard Title Banner
st.markdown("""
<div class="main-header">
    <h1>Health Insurance Claim Predictor</h1>
    <p>Predict medical costs instantly using optimized Machine Learning algorithms</p>
</div>
""", unsafe_allow_html=True)

# Sidebar - Model Information & Info Block
st.sidebar.markdown("### 📊 System Metadata")
if ARTIFACTS_AVAILABLE:
    try:
        model_payload = load_artifact("models/best_model.joblib")
        best_model_name = model_payload.get('model_name', 'Random Forest')
        target_scale = model_payload.get('target_scale', 'original')
        r2 = model_payload.get('r2', 0.8813)
        rmse = model_payload.get('rmse', 4183.87)
        
        st.sidebar.markdown(f"""
        <div class="metric-box">
            <div class="metric-title">Active Model</div>
            <div class="metric-val">{best_model_name}</div>
        </div>
        <div class="metric-box">
            <div class="metric-title">Target Scale</div>
            <div class="metric-val">{target_scale.capitalize()}</div>
        </div>
        <div class="metric-box">
            <div class="metric-title">R² Score (Test)</div>
            <div class="metric-val">{r2:.4f}</div>
        </div>
        <div class="metric-box">
            <div class="metric-title">Avg Error (RMSE)</div>
            <div class="metric-val">${rmse:,.2f}</div>
        </div>
        """, unsafe_allow_html=True)
    except Exception as e:
        st.sidebar.warning(f"Metadata load error: {e}")
else:
    st.sidebar.error("Model artifacts not loaded.")

st.sidebar.markdown("---")
st.sidebar.markdown("""
### ℹ️ How it works
This application uses a regression model trained on the Medical Cost Personal Dataset. It predicts annual medical charges billed by health insurance companies based on demographics and lifestyle risk factors.
""")

# Check model files existence
preprocessor_path = "models/preprocessor.joblib"
model_path = "models/best_model.joblib"
models_trained = os.path.exists(preprocessor_path) and os.path.exists(model_path)

if not models_trained:
    st.error("⚠️ **Model files not found!** Please run the training script (`python src/train.py`) first to generate the models and preprocessors.")
    st.info("To train the models from your terminal, run: `python src/train.py` in the project directory.")
else:
    # Build Main Layout
    st.subheader("📝 Enter Policyholder Attributes")
    
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.slider("Age", min_value=18, max_value=100, value=35, help="Age of the primary beneficiary")
            bmi = st.slider("BMI (Body Mass Index)", min_value=10.0, max_value=60.0, value=28.0, step=0.1, help="Body mass index (weight in kg / height² in m)")
            children = st.number_input("Number of Children", min_value=0, max_value=10, value=1, step=1, help="Number of children/dependents covered by health insurance")
            
        with col2:
            sex = st.selectbox("Sex / Gender", options=["female", "male"], index=0, help="Biological sex of the beneficiary")
            smoker = st.selectbox("Smoker Status", options=["no", "yes"], index=0, help="Whether the beneficiary smokes regularly")
            region = st.selectbox("Residential Region", options=["northeast", "northwest", "southeast", "southwest"], index=0, help="Residential region in the US")
            
        st.markdown("<br>", unsafe_allow_html=True)
        submit_btn = st.form_submit_button("Generate Prediction", type="primary")
        
    if submit_btn:
        with st.spinner("Calculating health insurance charges..."):
            try:
                # Generate prediction
                charge = predict_charges(
                    age=age,
                    sex=sex,
                    bmi=bmi,
                    children=children,
                    smoker=smoker,
                    region=region,
                    preprocessor_path=preprocessor_path,
                    model_path=model_path
                )
                
                # Show results card
                st.markdown(f"""
                <div class="result-card">
                    <h3>Estimated Annual Insurance Premium</h3>
                    <div class="result-value">${charge:,.2f}</div>
                    <p>This estimate is based on the demographic and risk profile details provided above.</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Risk Analysis Breakdown
                st.subheader("🔍 Health Risk & Premium Analysis")
                
                if smoker == "yes" and bmi >= 30.0:
                    st.markdown("""
                    <div class="danger-card">
                        <h4>⚠️ Critical Risk Factor: Obese Smoker Combination</h4>
                        <p>Our model identifies the combination of <strong>smoking</strong> and <strong>obesity (BMI &ge; 30)</strong> as the single most critical driver of high medical charges. Policyholders in this category experience an exponential jump in insurance costs (averaging $30,000 to $60,000+) due to high risk profiles for cardiovascular and chronic diseases.</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                elif smoker == "yes":
                    st.markdown("""
                    <div class="warning-card">
                        <h4>⚠️ High Risk Factor: Smoking Status</h4>
                        <p><strong>Smoking</strong> is the strongest individual predictor in our model. On average, smoking increases insurance premiums by 4.5x compared to non-smokers. Quitting smoking can significantly lower health risk profiles and future insurance charges.</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                elif bmi >= 30.0:
                    st.markdown("""
                    <div class="warning-card">
                        <h4>⚠️ Moderate Risk Factor: Obese BMI Tier</h4>
                        <p>A <strong>BMI of 30 or higher</strong> indicates clinical obesity. While charges are substantially lower for non-smokers, obesity increases the risk of metabolic syndromes and joint issues, leading to higher baseline premiums. Maintaining a balanced diet and regular physical activity can mitigate these costs.</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                elif smoker == "no" and 18.5 <= bmi < 25.0:
                    st.markdown("""
                    <div class="success-card">
                        <h4>✅ Healthy Profile Bonus</h4>
                        <p>Your profile falls under the <strong>optimal healthy range</strong>: non-smoker with a normal BMI (18.5 - 24.9). This represents the lowest medical risk category, qualifying you for the most competitive health insurance premiums.</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                # Other minor details
                st.info(f"💡 **Additional Info:** As age increases, premium costs scale linearly by approximately $250–$300 per year. Currently, the policyholder has **{children}** dependent(s) covered under the policy.")
                
            except Exception as ex:
                st.error(f"Inference failed with error: {ex}")
