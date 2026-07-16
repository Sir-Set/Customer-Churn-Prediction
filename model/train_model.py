"""
Customer Churn Prediction - Model Training Script
Trains multiple models and saves the best one using a user-provided churn dataset.
"""

import pandas as pd
import numpy as np
import joblib
import os
import json
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / 'model'
CHARTS_DIR = BASE_DIR / 'static' / 'charts'


def _normalize_target_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors='coerce')
    numeric_first = pd.to_numeric(series, errors='coerce')
    if numeric_first.notna().mean() > 0.95:
        return numeric_first
    cleaned = series.astype(str).str.strip().str.lower()
    normalized = cleaned.map({
        'yes': 1, 'no': 0,
        'true': 1, 'false': 0,
        'churn': 1, 'not churn': 0,
        '1': 1, '0': 0
    })
    return normalized


def normalize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize incoming dataset to a generic churn schema."""
    df = df.copy()

    target_candidates = ['Churn', 'churn', 'Exited', 'exited', 'Attrition', 'attrition', 'is_churn']
    target_col = next((col for col in target_candidates if col in df.columns), None)
    if target_col is None:
        raise ValueError(
            "Could not find churn target column. Expected one of: "
            + ", ".join(target_candidates)
        )

    df = df.rename(columns={target_col: 'Churn'})
    df['Churn'] = _normalize_target_series(df['Churn'])
    if df['Churn'].isna().any():
        before = len(df)
        df = df.dropna(subset=['Churn']).copy()
        dropped = before - len(df)
        print(f"Dropped {dropped} rows with invalid/missing churn labels.")
    df['Churn'] = df['Churn'].astype(int)

    id_like = [c for c in df.columns if c.lower() in {'customerid', 'customer_id', 'id', 'userid', 'user_id'}]
    if id_like:
        df = df.drop(columns=id_like)

    for col in df.columns:
        if col == 'Churn':
            continue
        if df[col].dtype == object:
            # Try numeric conversion first; keep categorical if conversion fails heavily.
            converted = pd.to_numeric(df[col], errors='coerce')
            if converted.notna().mean() > 0.9:
                df[col] = converted

    for col in df.columns:
        if col == 'Churn':
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna('Unknown').astype(str)

    return df


def load_kaggle_dataset():
    """Load a user CSV first, otherwise Kaggle Telco as default."""
    default_kaggle_training_csv = (
        Path.home()
        / '.cache'
        / 'kagglehub'
        / 'datasets'
        / 'muhammadshahidazeem'
        / 'customer-churn-dataset'
        / 'versions'
        / '1'
        / 'customer_churn_dataset-training-master.csv'
    )
    env_csv = os.environ.get('CHURN_DATASET_PATH')
    candidate_paths = []
    if env_csv:
        candidate_paths.append(Path(env_csv))
    candidate_paths.extend([
        BASE_DIR / 'data' / 'shopping_churn.csv',
        default_kaggle_training_csv,
    ])

    for candidate in candidate_paths:
        if candidate.exists():
            df = pd.read_csv(candidate)
            print(f"Loaded dataset from local path: {candidate}")
            return normalize_dataset(df)

    try:
        import kagglehub

        dataset_root = Path(kagglehub.dataset_download('blastchar/telco-customer-churn'))
        csv_candidates = list(dataset_root.rglob('*.csv'))
        if not csv_candidates:
            raise FileNotFoundError('No CSV file found in downloaded Kaggle dataset.')
        df = pd.read_csv(csv_candidates[0], low_memory=False)
        print(f"Loaded dataset from Kaggle: {csv_candidates[0]}")
        return normalize_dataset(df)
    except Exception as kaggle_error:
        print(f"Kaggle download unavailable: {kaggle_error}")

    # Fallback mirror to keep training unblocked.
    fallback_url = (
        'https://raw.githubusercontent.com/blastchar/'
        'telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv'
    )
    df = pd.read_csv(fallback_url, low_memory=False)
    print(f"Loaded dataset from fallback mirror: {fallback_url}")
    return normalize_dataset(df)


# ─────────────────────────────────────────────────────────────
# 2. Preprocessing
# ─────────────────────────────────────────────────────────────
def preprocess(df):
    df = df.copy()
    categorical_cols = [c for c in df.columns if c != 'Churn' and not pd.api.types.is_numeric_dtype(df[c])]
    binary_cols = [c for c in categorical_cols if df[c].nunique(dropna=False) <= 2]
    multi_cols = [c for c in categorical_cols if c not in binary_cols]
    numeric_cols = [c for c in df.columns if c != 'Churn' and c not in categorical_cols]

    for col in binary_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

    df = pd.get_dummies(df, columns=multi_cols, drop_first=False)
    feature_cols = [c for c in df.columns if c != 'Churn']
    return df, feature_cols, binary_cols, multi_cols, numeric_cols


def build_encoders(df_raw, binary_cols, multi_cols):
    """Return label encoders and dummies columns for inference."""
    encoders = {}
    for col in binary_cols:
        le = LabelEncoder()
        le.fit(df_raw[col])
        encoders[col] = le

    if multi_cols:
        dummy_template = pd.get_dummies(df_raw[multi_cols], drop_first=False)
        dummy_cols = list(dummy_template.columns)
    else:
        dummy_cols = []
    return encoders, dummy_cols, multi_cols


# ─────────────────────────────────────────────────────────────
# 3. Train & Evaluate
# ─────────────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        'name': name,
        'accuracy': round(accuracy_score(y_test, y_pred), 4),
        'precision': round(precision_score(y_test, y_pred), 4),
        'recall': round(recall_score(y_test, y_pred), 4),
        'f1': round(f1_score(y_test, y_pred), 4),
        'roc_auc': round(roc_auc_score(y_test, y_prob), 4),
    }
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    for k, v in metrics.items():
        if k != 'name':
            print(f"  {k:12s}: {v}")
    return metrics


def train():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(CHARTS_DIR, exist_ok=True)

    print("Loading dataset...")
    df = load_kaggle_dataset()
    df.to_csv(MODEL_DIR / 'dataset.csv', index=False)
    print(f"Dataset: {df.shape} | Churn rate: {df['Churn'].mean():.2%}")

    # Save encoders
    df_proc, feature_cols, binary_cols, multi_cols, numeric_cols = preprocess(df)
    encoders, dummy_cols, multi_cols = build_encoders(df, binary_cols, multi_cols)
    joblib.dump(encoders, MODEL_DIR / 'label_encoders.pkl')
    joblib.dump(dummy_cols, MODEL_DIR / 'dummy_cols.pkl')
    joblib.dump(multi_cols, MODEL_DIR / 'multi_cols.pkl')
    joblib.dump(numeric_cols, MODEL_DIR / 'numeric_cols.pkl')

    # Preprocess
    X = df_proc[feature_cols]
    y = df_proc['Churn']

    joblib.dump(list(X.columns), MODEL_DIR / 'feature_cols.pkl')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # SMOTE to handle class imbalance
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_res)
    X_test_sc = scaler.transform(X_test)
    joblib.dump(scaler, MODEL_DIR / 'scaler.pkl')

    # ── Define models ──
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, random_state=42),
    }
    if XGBClassifier is not None:
        models['XGBoost'] = XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42
        )
    else:
        print("XGBoost is unavailable in this environment; continuing with scikit-learn models.")

    results = []
    trained_models = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        if name == 'Logistic Regression':
            model.fit(X_train_sc, y_train_res)
            metrics = evaluate_model(model, X_test_sc, y_test, name)
        else:
            model.fit(X_train_res, y_train_res)
            metrics = evaluate_model(model, X_test, y_test, name)
        results.append(metrics)
        trained_models[name] = model

    # Pick best by F1
    best = max(results, key=lambda r: r['f1'])
    print(f"\n[BEST] Best Model: {best['name']} (F1={best['f1']}))")

    best_model = trained_models[best['name']]
    joblib.dump(best_model, MODEL_DIR / 'best_model.pkl')

    # Save all results
    with open(MODEL_DIR / 'model_metrics.json', 'w') as f:
        json.dump(results, f, indent=2)

    # ── Feature Importance Chart ──
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(feat_imp)))
        feat_imp.plot(kind='barh', ax=ax, color=colors[::-1])
        ax.set_title('Top 15 Feature Importances', fontsize=14, fontweight='bold')
        ax.set_xlabel('Importance Score')
        ax.invert_yaxis()
        plt.tight_layout()
        plt.savefig(CHARTS_DIR / 'feature_importance.png', dpi=100, bbox_inches='tight',
                    facecolor='#1a1a2e')
        plt.close()

    # ── Confusion Matrix ──
    if best['name'] == 'Logistic Regression':
        y_pred = best_model.predict(X_test_sc)
    else:
        y_pred = best_model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'])
    ax.set_title('Confusion Matrix', fontsize=13, fontweight='bold')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'confusion_matrix.png', dpi=100, bbox_inches='tight')
    plt.close()

    # ── Churn Distribution ──
    fig, ax = plt.subplots(figsize=(6, 4))
    churn_counts = df['Churn'].value_counts()
    colors_pie = ['#4ade80', '#f87171']
    ax.pie(churn_counts.values, labels=['No Churn', 'Churn'], autopct='%1.1f%%',
           colors=colors_pie, startangle=90, textprops={'fontsize': 12})
    ax.set_title('Churn Distribution in Dataset', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'churn_distribution.png', dpi=100, bbox_inches='tight')
    plt.close()

    # ── Model Comparison Chart ──
    metrics_names = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    model_names = [r['name'] for r in results]
    x = np.arange(len(metrics_names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))
    colors_bar = ['#6366f1', '#22d3ee', '#f59e0b', '#ef4444']
    for i, (res, col) in enumerate(zip(results, colors_bar)):
        vals = [res[m] for m in metrics_names]
        ax.bar(x + i * width, vals, width, label=res['name'], color=col, alpha=0.85)

    ax.set_xlabel('Metric')
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison', fontsize=13, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(metrics_names)
    ax.legend()
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'model_comparison.png', dpi=100, bbox_inches='tight')
    plt.close()

    print("\n[DONE] Model training complete. All artifacts saved.")
    return best['name'], results


if __name__ == '__main__':
    train()
