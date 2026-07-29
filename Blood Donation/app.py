import os
import json
import pandas as pd
import streamlit as st
from PIL import Image

from src.chatbot import BloodDonationChatbot
from src.prediction import DonorPredictor

# Page Configuration
st.set_page_config(
    page_title="Blood Donation AI - Chatbot & Return Predictor",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (CSS Injection)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #e53935 0%, #b71c1c 100%);
        color: white;
        padding: 24px 32px;
        border-radius: 16px;
        box-shadow: 0 10px 25px rgba(229, 57, 53, 0.25);
        margin-bottom: 24px;
    }
    
    .main-header h1 {
        margin: 0;
        font-weight: 700;
        font-size: 2.2rem;
        color: white;
    }
    
    .main-header p {
        margin: 6px 0 0 0;
        font-size: 1.05rem;
        opacity: 0.92;
    }
    
    .stMetric {
        background-color: #fcfcfc;
        border: 1px solid #eee;
        border-radius: 12px;
        padding: 12px;
    }
    
    .badge-intent {
        background-color: #ffebee;
        color: #c62828;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }

    .prediction-card-high {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        border-left: 6px solid #2e7d32;
        border-radius: 12px;
        padding: 20px;
        color: #1b5e20;
        margin-top: 16px;
    }

    .prediction-card-low {
        background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%);
        border-left: 6px solid #e65100;
        border-radius: 12px;
        padding: 20px;
        color: #e65100;
        margin-top: 16px;
    }

    .quick-chip {
        display: inline-block;
        background-color: #f1f3f4;
        color: #3c4043;
        border-radius: 16px;
        padding: 6px 14px;
        margin: 4px;
        font-size: 0.88rem;
        cursor: pointer;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! 🩸 Welcome to the Blood Donation AI Hub. Ask me any question about blood donation eligibility, process, blood types, or try our ML Donor Return Predictor!",
            "intent": "greeting",
            "confidence": 1.0
        }
    ]

# Lazy Load Models
@st.cache_resource
def load_chatbot():
    return BloodDonationChatbot()

@st.cache_resource
def load_predictor():
    return DonorPredictor()

bot = load_chatbot()
predictor = load_predictor()

# App Header
st.markdown("""
<div class="main-header">
    <h1>🩸 Blood Donation Information Chatbot & Predictor</h1>
    <p>Combining Deep Learning NLP Intent Classification with Machine Learning Donor Return Analytics</p>
</div>
""", unsafe_allow_html=True)

# Sidebar Information
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3063/3063206.png", width=90)
    st.title("🩸 Navigation & Info")
    st.info("""
    **Dataset**: Kaggle / UCI Blood Transfusion Service Center Dataset.
    
    **Features**:
    - **NLP Chatbot**: 20 intent categories with NLTK & Keras/MLP Neural Network.
    - **ML Predictor**: Trained on donor Recency, Frequency, Monetary, and Time to score donation likelihood.
    - **EDA Dashboard**: Interactive visualizations and model benchmarks.
    """)
    st.markdown("---")
    st.caption("Developed for Data Science & AI Blood Donation Awareness")

# Navigation Tabs
tab1, tab2, tab3 = st.tabs([
    "💬 AI Chatbot", 
    "🩸 Donor Return Predictor", 
    "📊 Dataset EDA & Model Comparison"
])

# ==========================================
# TAB 1: INTENT CHATBOT
# ==========================================
with tab1:
    st.subheader("💬 Chat with Blood Donation AI Assistant")
    st.caption("Ask questions in natural language. Click quick prompts or type below.")

    # Quick Suggestion Chips
    st.write("**Quick Questions:**")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("Am I eligible to donate?", key="chip1"):
            st.session_state.user_input = "Am I eligible to donate blood?"
    with col2:
        if st.button("How often can I donate?", key="chip2"):
            st.session_state.user_input = "How often can I donate blood?"
    with col3:
        if st.button("Universal blood type info?", key="chip3"):
            st.session_state.user_input = "Which blood type is the universal donor?"
    with col4:
        if st.button("Predict my donation likelihood", key="chip4"):
            st.session_state.user_input = "Will I be eligible to donate blood again?"

    # Display Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("intent") and msg["role"] == "assistant":
                st.markdown(f"<span class='badge-intent'>Detected Intent: {msg['intent']} ({msg.get('confidence', 0)*100:.1f}%)</span>", unsafe_allow_html=True)

    # Chat Input Box
    prompt = st.chat_input("Type your blood donation query here...")
    
    # Handle chip click injection
    if "user_input" in st.session_state and st.session_state.user_input:
        prompt = st.session_state.user_input
        del st.session_state.user_input

    if prompt:
        # User message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        # Bot response
        res, tag, conf, is_pred = bot.get_response(prompt)
        
        st.session_state.messages.append({
            "role": "assistant",
            "content": res,
            "intent": tag,
            "confidence": conf
        })

        with st.chat_message("assistant"):
            st.write(res)
            st.markdown(f"<span class='badge-intent'>Detected Intent: {tag} ({conf*100:.1f}%)</span>", unsafe_allow_html=True)

            if is_pred:
                st.warning("👉 You triggered the Donor Return Predictor! Switch to the **🩸 Donor Return Predictor** tab or use quick form below.")

# ==========================================
# TAB 2: DONOR PREDICTOR
# ==========================================
with tab2:
    st.subheader("🩸 Predict Donor Return Likelihood")
    st.markdown("Enter donor history details to compute donation return likelihood using our trained Machine Learning Neural Network.")

    col_form, col_res = st.columns([1, 1])

    with col_form:
        st.markdown("### 📝 Donor Features")
        recency = st.slider("Recency (Months since last donation)", min_value=0, max_value=72, value=2, help="How many months ago was your last blood donation?")
        frequency = st.number_input("Frequency (Total number of donations)", min_value=1, max_value=100, value=5, help="Total number of times donated")
        
        # Calculate default monetary volume (250 c.c. per donation)
        default_monetary = int(frequency * 250)
        monetary = st.number_input("Monetary (Total blood donated in c.c.)", min_value=250, max_value=25000, value=default_monetary, help="Typically 250 c.c. per donation")
        
        time_since_first = st.slider("Time (Months since first donation)", min_value=0, max_value=120, value=24, help="Total months since your very first blood donation")

        predict_btn = st.button("🔮 Calculate Likelihood", type="primary")

    with col_res:
        st.markdown("### 📈 Prediction Output")
        
        # Run prediction
        res = predictor.predict(recency, frequency, monetary, time_since_first)
        prob = res['probability']
        prediction = res['prediction']
        status = res['status']
        advice = res['advice']

        st.metric(label="Donation Return Probability", value=f"{prob:.1f}%")
        st.progress(float(prob / 100.0))

        if prediction == 1:
            st.markdown(f"""
            <div class="prediction-card-high">
                <h3>✅ {status}</h3>
                <p>Based on your donation history (Recency: {recency} mo, Frequency: {frequency} times), our ML model classifies you as a <strong>High Likelihood Donor</strong> for upcoming donation campaigns!</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="prediction-card-low">
                <h3>⚠️ {status}</h3>
                <p>Based on your donation history, our ML model indicates a lower return probability. Encouraging regular donations can boost your return likelihood!</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("#### 💡 Tailored Donor Advice:")
        for a in advice:
            st.write(a)

# ==========================================
# TAB 3: EDA & MODEL DASHBOARD
# ==========================================
with tab3:
    st.subheader("📊 Dataset Exploratory Analysis & Model Benchmark")
    st.markdown("Analysis of the **Blood Transfusion Service Center Dataset** (Kaggle/UCI ML Repository).")

    # Dataset Summary Metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Donors (Rows)", "748")
    c2.metric("Input Features", "4 (R, F, M, T)")
    c3.metric("Recent Donors (Target = 1)", "178 (23.8%)")
    c4.metric("Non-Return Donors (Target = 0)", "570 (76.2%)")

    st.markdown("---")

    # EDA Visualizations
    st.markdown("### 🖼️ Visual Data Distributions")
    col_img1, col_img2 = st.columns(2)

    with col_img1:
        st.markdown("#### 1. Target Class Imbalance")
        class_img = os.path.join("eda_plots", "class_distribution.png")
        if os.path.exists(class_img):
            st.image(class_img, width="stretch")

    with col_img2:
        st.markdown("#### 2. Feature Correlation Heatmap")
        corr_img = os.path.join("eda_plots", "correlation_heatmap.png")
        if os.path.exists(corr_img):
            st.image(corr_img, width="stretch")

    st.markdown("#### 3. Feature Distributions by Target Class")
    dist_img = os.path.join("eda_plots", "feature_distributions.png")
    if os.path.exists(dist_img):
        st.image(dist_img, width="stretch")

    st.markdown("---")

    # Model Performance Comparison Table
    st.markdown("### 🏆 Machine Learning Model Benchmark")
    metrics_path = os.path.join("models", "model_comparison.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics_data = json.load(f)

        best_model = metrics_data.get("best_model_name", "")
        st.success(f"🏆 **Selected Champion Model**: `{best_model}`")

        comparison_list = []
        for model_name, metrics in metrics_data.items():
            if model_name != "best_model_name":
                comparison_list.append({
                    "Model": model_name,
                    "Accuracy": f"{metrics['Accuracy']*100:.2f}%",
                    "Precision": f"{metrics['Precision']*100:.2f}%",
                    "Recall": f"{metrics['Recall']*100:.2f}%",
                    "F1-Score": f"{metrics['F1-Score']:.4f}",
                    "ROC-AUC": f"{metrics['ROC-AUC']:.4f}"
                })
        
        st.table(pd.DataFrame(comparison_list))
