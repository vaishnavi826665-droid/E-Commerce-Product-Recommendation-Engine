"""
Customer Churn Prediction — Telco SaaS Subscription
=====================================================
IE 7275: Data Mining in Engineering
Northeastern University
Author: Vaishnavi Pabba
Model:  Logistic Regression (class_weight='balanced')
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model    import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import (
    accuracy_score, recall_score, precision_score,
    f1_score, roc_auc_score, confusion_matrix,
    roc_curve, classification_report
)


# ─────────────────────────────────────────────
# STEP 1: GENERATE / LOAD DATASET
# Synthetic dataset mirroring IBM Telco Churn
# (replace with real Kaggle dataset for production)
# ─────────────────────────────────────────────
def generate_dataset(n: int = 7043, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic Telco churn dataset.
    Mirrors statistical properties of IBM/Kaggle Telco dataset.
    For real data: pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    """
    np.random.seed(seed)

    tenure     = np.random.gamma(3, 10, n).clip(1, 72).astype(int)
    contract   = np.random.choice(['Month-to-month', 'One year', 'Two year'], n, p=[0.55, 0.24, 0.21])
    internet   = np.random.choice(['DSL', 'Fiber optic', 'No'], n, p=[0.34, 0.44, 0.22])
    online_sec = np.random.choice(['Yes', 'No'], n, p=[0.29, 0.71])
    tech_sup   = np.random.choice(['Yes', 'No'], n, p=[0.29, 0.71])
    streaming  = np.random.choice(['Yes', 'No'], n, p=[0.38, 0.62])
    monthly    = np.round(np.random.normal(65, 30, n).clip(18, 119), 2)
    total      = np.round(monthly * tenure * np.random.uniform(0.9, 1.05, n), 2)
    payment    = np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], n)
    senior     = np.random.binomial(1, 0.16, n)
    partner    = np.random.choice([1, 0], n)
    dependents = np.random.choice([1, 0], n, p=[0.3, 0.7])

    # Realistic churn probability based on known drivers
    churn_prob = np.clip(
        0.40 * (contract == 'Month-to-month') +
        0.20 * (tenure < 12) +
        0.15 * (internet == 'Fiber optic') +
        0.10 * (online_sec == 'No') +
        0.08 * (monthly > 80) +
        0.07 * (payment == 'Electronic check') -
        0.15 * (tenure > 36) -
        0.10 * (contract == 'Two year') -
        0.05 * (online_sec == 'Yes'),
        0.02, 0.92
    )
    churn = np.random.binomial(1, churn_prob, n)

    df = pd.DataFrame({
        'tenure':            tenure.astype(float),
        'SeniorCitizen':     senior,
        'Partner':           partner,
        'Dependents':        dependents,
        'MonthlyCharges':    monthly,
        'TotalCharges':      total,
        'ContractMonthly':   (contract == 'Month-to-month').astype(int),
        'ContractOneYear':   (contract == 'One year').astype(int),
        'InternetFiber':     (internet == 'Fiber optic').astype(int),
        'InternetDSL':       (internet == 'DSL').astype(int),
        'OnlineSecurity':    (online_sec == 'Yes').astype(int),
        'TechSupport':       (tech_sup == 'Yes').astype(int),
        'Streaming':         (streaming == 'Yes').astype(int),
        'PaymentElectronic': (payment == 'Electronic check').astype(int),
        'Churn':             churn
    })

    return df


# ─────────────────────────────────────────────
# STEP 2: PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> tuple:
    """
    Clean, normalize and prepare features for model.
    Returns X (features) and y (target).
    """
    # Impute missing values
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

    # Standardize continuous features (z-score normalization)
    scaler = StandardScaler()
    df[['tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.fit_transform(
        df[['tenure', 'MonthlyCharges', 'TotalCharges']]
    )

    X = df.drop('Churn', axis=1)
    y = df['Churn']

    print(f"Features: {X.shape[1]}")
    print(f"Records:  {len(X)}")
    print(f"Churn rate: {y.mean():.1%}")

    return X, y


# ─────────────────────────────────────────────
# STEP 3: TRAIN MODEL
# ─────────────────────────────────────────────
def train_model(X_train, y_train) -> LogisticRegression:
    """
    Train Logistic Regression with balanced class weights.
    class_weight='balanced' handles 26.5% class imbalance
    by penalizing misclassifying churners more.
    """
    model = LogisticRegression(
        class_weight='balanced',  # handles class imbalance
        max_iter=1000,
        random_state=42
    )
    model.fit(X_train, y_train)
    print(f"Model trained — converged in {model.n_iter_[0]} iterations")
    return model


# ─────────────────────────────────────────────
# STEP 4: EVALUATE
# ─────────────────────────────────────────────
def evaluate(model, X_test, y_test) -> dict:
    """
    Evaluate model and print full results.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        'accuracy':  accuracy_score(y_test, y_pred),
        'recall':    recall_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'f1':        f1_score(y_test, y_pred),
        'auc_roc':   roc_auc_score(y_test, y_prob),
        'cm':        confusion_matrix(y_test, y_pred),
        'y_pred':    y_pred,
        'y_prob':    y_prob,
    }

    print("\n" + "="*50)
    print("  MODEL PERFORMANCE")
    print("="*50)
    print(f"  Accuracy:   {metrics['accuracy']:.4f}  (OKR: >=0.85)")
    print(f"  Recall:     {metrics['recall']:.4f}  (OKR: >=0.78) <- PRIORITY")
    print(f"  Precision:  {metrics['precision']:.4f}")
    print(f"  F1-Score:   {metrics['f1']:.4f}")
    print(f"  AUC-ROC:    {metrics['auc_roc']:.4f}  (OKR: >=0.85)")
    print("="*50)

    cm = metrics['cm']
    print(f"\n  Confusion Matrix:")
    print(f"  True Negatives  (retained, correct): {cm[0][0]}")
    print(f"  False Positives (retained, flagged):  {cm[0][1]}")
    print(f"  False Negatives (churned, MISSED):    {cm[1][0]}  <- minimize")
    print(f"  True Positives  (churned, caught):    {cm[1][1]}")

    return metrics


# ─────────────────────────────────────────────
# STEP 5: TOP CHURN DRIVERS
# ─────────────────────────────────────────────
def churn_drivers(model, X) -> pd.DataFrame:
    """
    Extract top churn drivers from logistic regression coefficients.
    Positive = increases churn risk, Negative = protective.
    """
    coef_df = pd.DataFrame({
        'Feature':     X.columns,
        'Coefficient': model.coef_[0]
    })
    coef_df = coef_df.reindex(
        coef_df['Coefficient'].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)

    print("\nTop 5 Churn Drivers:")
    print(f"{'Rank':<5} {'Feature':<25} {'Coefficient':>12} {'Direction'}")
    print("-"*60)
    for i, row in coef_df.head(5).iterrows():
        direction = "increases churn" if row['Coefficient'] > 0 else "reduces churn"
        print(f"#{i+1:<4} {row['Feature']:<25} {row['Coefficient']:>12.3f}  {direction}")

    return coef_df


# ─────────────────────────────────────────────
# STEP 6: VISUALIZE
# ─────────────────────────────────────────────
def visualize(model, X_test, y_test, metrics, coef_df):
    """
    Generate 4-panel results visualization.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle('Customer Churn Prediction — Logistic Regression\nVaishnavi Pabba | IE 7275 | Northeastern University',
                 fontsize=13, fontweight='bold')

    # 1. Confusion Matrix
    sns.heatmap(metrics['cm'], annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                xticklabels=['Retained', 'Churned'],
                yticklabels=['Retained', 'Churned'],
                annot_kws={'size': 14, 'weight': 'bold'})
    axes[0, 0].set_title('Confusion Matrix', fontweight='bold')
    axes[0, 0].set_ylabel('Actual')
    axes[0, 0].set_xlabel('Predicted')

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, metrics['y_prob'])
    axes[0, 1].plot(fpr, tpr, color='#111827', lw=2.5,
                    label=f"AUC = {metrics['auc_roc']:.3f}")
    axes[0, 1].plot([0, 1], [0, 1], 'k--', lw=1, label='Random baseline')
    axes[0, 1].fill_between(fpr, tpr, alpha=0.08, color='#111827')
    axes[0, 1].set_title('ROC Curve', fontweight='bold')
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].legend()

    # 3. Feature Coefficients
    top10 = coef_df.head(10)
    colors_bar = ['#374151' if c > 0 else '#9CA3AF' for c in top10['Coefficient']]
    axes[1, 0].barh(range(len(top10)), top10['Coefficient'], color=colors_bar, alpha=0.85)
    axes[1, 0].set_yticks(range(len(top10)))
    axes[1, 0].set_yticklabels(top10['Feature'], fontsize=9)
    axes[1, 0].axvline(0, color='black', lw=0.8)
    axes[1, 0].set_title('Top 10 Churn Drivers\n(Dark = increases risk | Light = protective)',
                          fontweight='bold')
    axes[1, 0].set_xlabel('Logistic Regression Coefficient')

    # 4. Metrics vs OKR targets
    met_names = ['Accuracy', 'Recall', 'Precision', 'F1', 'AUC-ROC']
    met_vals  = [metrics['accuracy'], metrics['recall'], metrics['precision'],
                 metrics['f1'], metrics['auc_roc']]
    axes[1, 1].bar(met_names, met_vals, color='#374151', alpha=0.85)
    for i, v in enumerate(met_vals):
        axes[1, 1].text(i, v + 0.012, f'{v:.3f}', ha='center', fontsize=10, fontweight='bold')
    axes[1, 1].axhline(0.85, color='black', linestyle='--', lw=1.5, alpha=0.6, label='Target 0.85')
    axes[1, 1].axhline(0.78, color='gray',  linestyle='--', lw=1.5, alpha=0.6, label='Target 0.78')
    axes[1, 1].set_ylim(0, 1.2)
    axes[1, 1].set_title('Performance vs OKR Targets', fontweight='bold')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig('churn_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\nChart saved as churn_results.png")


# ─────────────────────────────────────────────
# STEP 7: PREDICT NEW CUSTOMER
# ─────────────────────────────────────────────
def predict_customer(model, tenure_months, monthly_charges, contract_monthly,
                     has_security, fiber_optic, electronic_check):
    """
    Predict churn probability for a new customer.
    """
    # Approximate standardization
    tenure_s  = (tenure_months - 29) / 17
    charges_s = (monthly_charges - 65) / 30
    total_s   = (monthly_charges * tenure_months - 1900) / 1600

    customer = pd.DataFrame([{
        'tenure':            tenure_s,
        'SeniorCitizen':     0,
        'Partner':           0,
        'Dependents':        0,
        'MonthlyCharges':    charges_s,
        'TotalCharges':      total_s,
        'ContractMonthly':   1 if contract_monthly else 0,
        'ContractOneYear':   0,
        'InternetFiber':     1 if fiber_optic else 0,
        'InternetDSL':       0,
        'OnlineSecurity':    1 if has_security else 0,
        'TechSupport':       0,
        'Streaming':         0,
        'PaymentElectronic': 1 if electronic_check else 0,
    }])

    prob = model.predict_proba(customer)[0][1]
    risk = 'HIGH' if prob > 0.6 else 'MEDIUM' if prob > 0.35 else 'LOW'
    return prob, risk


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("Customer Churn Prediction — Telco SaaS")
    print("=" * 50)

    # 1. Load data
    df = generate_dataset()
    print(f"Dataset loaded: {df.shape}")

    # 2. Preprocess
    X, y = preprocess(df)

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # 4. Train
    model = train_model(X_train, y_train)

    # 5. Evaluate
    metrics = evaluate(model, X_test, y_test)

    # 6. Churn drivers
    coef_df = churn_drivers(model, X)

    # 7. Visualize
    visualize(model, X_test, y_test, metrics, coef_df)

    # 8. Score a new customer
    print("\n--- New Customer Prediction ---")
    prob, risk = predict_customer(
        model,
        tenure_months=5,
        monthly_charges=95,
        contract_monthly=True,
        has_security=False,
        fiber_optic=True,
        electronic_check=True
    )
    print(f"Customer: new, high spend, month-to-month, no security")
    print(f"Churn probability: {prob:.1%}  |  Risk: {risk}")
