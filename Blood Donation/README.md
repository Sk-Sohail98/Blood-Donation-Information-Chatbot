# 🩸 Blood Donation Information Chatbot & ML Donor Prediction System

An end-to-end Data Science & Artificial Intelligence project combining an **NLP-based Deep Learning Intent Chatbot** with a **Machine Learning Donor Return Prediction Engine** trained on the UCI / Kaggle Blood Transfusion Service Center Dataset.

---

## 🌟 Key Features

1. **Intent-based NLP Deep Learning Chatbot**:
   - Classifies user queries across 20 blood donation intent categories (eligibility, age/weight rules, donation frequency, blood types/compatibility, emergency blood requests, myths vs. facts, etc.).
   - Preprocesses text using NLTK (tokenization, lowercasing, lemmatization, Bag-of-Words).
   - Deep Learning Neural Network architecture trained with Dropout and Softmax classification.

2. **ML Donor Return Predictor**:
   - Machine Learning classifier trained on donor Recency, Frequency, Monetary (c.c. blood), and Time features.
   - Evaluates and compares **Logistic Regression**, **Random Forest**, and **Multi-Layer Perceptron / Keras Neural Network**.
   - Generates donor likelihood percentages and tailored return advice.

3. **Exploratory Data Analysis (EDA)**:
   - Visualizations of target class distributions, feature correlations, and boxplots.

4. **Interactive Streamlit Web Dashboard**:
   - **Tab 1: 💬 AI Chatbot** with message history, quick question chips, and intent confidence display.
   - **Tab 2: 🩸 Donor Return Predictor** with interactive feature sliders and live probability meter.
   - **Tab 3: 📊 Dataset EDA & Model Benchmark** displaying exploratory plots and side-by-side performance benchmarks.

---

## 📁 Project Structure

```
Blood Donation/
├── data/
│   ├── download_dataset.py       # Programmatic dataset fetcher & converter
│   ├── intents.json              # 20 Blood donation intents, patterns, and responses
│   ├── transfusion.data          # Raw UCI/Kaggle dataset
│   └── transfusion.csv           # Cleaned CSV with standardized headers
├── eda_plots/
│   ├── class_distribution.png    # EDA class distribution plot
│   ├── correlation_heatmap.png   # Feature correlation matrix plot
│   └── feature_distributions.png # Feature distribution boxplots
├── models/
│   ├── chatbot_model.pkl         # Trained NLP intent classifier neural network
│   ├── words.pkl                 # Lemmatized vocabulary
│   ├── classes.pkl               # Intent tags list
│   ├── donor_prediction_model.pkl# Champion ML prediction model
│   ├── model_scaler.pkl          # Feature standard scaler
│   └── model_comparison.json     # Multi-model evaluation benchmark
├── src/
│   ├── __init__.py               # Package init
│   ├── chatbot.py                # NLP Chatbot inference engine
│   └── prediction.py             # Donor prediction scoring engine
├── train_chatbot.py              # Script to train NLP chatbot model
├── train_prediction_model.py     # Script to train ML prediction models & run EDA
├── app.py                        # Streamlit Web Application
├── requirements.txt              # Project dependencies
└── README.md                     # Documentation
```

---

## 🚀 Quick Start & Execution

### 1. Installation

Install required dependencies:

```bash
pip install -r requirements.txt
```

### 2. Download Dataset & Download NLTK Data

Download NLTK tokenizer and lemmatizer data and fetch the dataset:

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"
python data/download_dataset.py
```

### 3. Train Models

Train the NLP Chatbot intent neural network:

```bash
python train_chatbot.py
```

Train the ML Donor Prediction models and generate EDA plots:

```bash
python train_prediction_model.py
```

### 4. Launch Web Application

Run the Streamlit interactive dashboard:

```bash
streamlit run app.py
```

The web application will open automatically at `http://localhost:8501`.

---

## 📊 Dataset Specifications

- **Dataset**: Blood Transfusion Service Center Dataset (UCI ML Repository / Kaggle)
- **Features**:
  - `Recency`: Months since last blood donation
  - `Frequency`: Total number of donations
  - `Monetary`: Total blood donated in c.c.
  - `Time`: Months since first blood donation
- **Target**: `Target` (1 = Donated in recent campaign, 0 = Did not donate)
