import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
)

# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "transfusion.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
EDA_PLOTS_DIR = os.path.join(BASE_DIR, "eda_plots")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(EDA_PLOTS_DIR, exist_ok=True)

PRED_MODEL_PATH = os.path.join(MODELS_DIR, "donor_prediction_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "model_scaler.pkl")

def perform_eda(df):
    print("--- Performing Exploratory Data Analysis (EDA) ---")
    sns.set_theme(style="whitegrid")
    
    # 1. Class Distribution Plot
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x='Target', palette='Set2')
    plt.title('Target Class Distribution (0 = No Return, 1 = Returned)', fontsize=12)
    plt.xlabel('Donated in Recent Campaign')
    plt.ylabel('Count')
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 5), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_PLOTS_DIR, 'class_distribution.png'), dpi=300)
    plt.close()
    print("Saved class_distribution.png")

    # 2. Correlation Heatmap
    plt.figure(figsize=(8, 6))
    corr = df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Correlation Heatmap', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_PLOTS_DIR, 'correlation_heatmap.png'), dpi=300)
    plt.close()
    print("Saved correlation_heatmap.png")

    # 3. Feature Distributions Boxplot / Histograms
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    features = ['Recency', 'Frequency', 'Monetary', 'Time']
    for idx, feature in enumerate(features):
        row, col = idx // 2, idx % 2
        sns.boxplot(data=df, x='Target', y=feature, ax=axes[row, col], palette='Set3')
        axes[row, col].set_title(f'{feature} by Target Class')
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_PLOTS_DIR, 'feature_distributions.png'), dpi=300)
    plt.close()
    print("Saved feature_distributions.png")

def train_and_evaluate_models():
    print("--- Training ML Classifier Models for Donor Prediction ---")
    
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run download_dataset.py first.")

    df = pd.read_csv(DATA_PATH)
    print("Dataset columns:", df.columns.tolist())
    print("Dataset shape:", df.shape)

    # Perform EDA
    perform_eda(df)

    # Prepare features and target
    X = df[['Recency', 'Frequency', 'Monetary', 'Time']]
    y = df['Target']

    # Train Test Split (80/20 stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Define Candidate Models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=6),
        'Keras / Neural Network (MLP)': MLPClassifier(
            hidden_layer_sizes=(64, 32), activation='relu', max_iter=500, random_state=42
        )
    }

    results = {}
    best_model_name = None
    best_f1 = -1
    best_model_obj = None

    print("\n--- Model Comparison Benchmark ---")
    for name, model in models.items():
        if name == 'Random Forest':
            # RF does not strictly require scaling, but using raw features
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            probs = model.predict_proba(X_test)[:, 1]
        else:
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
            probs = model.predict_proba(X_test_scaled)[:, 1]

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        auc = roc_auc_score(y_test, probs)

        results[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC-AUC': auc,
            'ModelObj': model
        }

        print(f"\n[{name}]")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  ROC-AUC:   {auc:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model_obj = model

    print(f"\n>>> Best Model Selected: {best_model_name} (F1-Score: {best_f1:.4f}) <<<")

    # Save Best Model and Scaler
    with open(PRED_MODEL_PATH, 'wb') as f:
        pickle.dump(best_model_obj, f)

    with open(SCALER_PATH, 'wb') as f:
        pickle.dump(scaler, f)

    # Save evaluation report JSON for Streamlit dashboard
    metrics_summary = {
        name: {k: v for k, v in res.items() if k != 'ModelObj'}
        for name, res in results.items()
    }
    metrics_summary['best_model_name'] = best_model_name
    
    with open(os.path.join(MODELS_DIR, "model_comparison.json"), "w") as f:
        json.dump(metrics_summary, f, indent=4)

    print(f"Saved best model to: {PRED_MODEL_PATH}")
    print(f"Saved scaler to: {SCALER_PATH}")
    return results

if __name__ == "__main__":
    train_and_evaluate_models()
