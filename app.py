"""
Customer Churn Prediction - Flask Backend API
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import warnings
warnings.filterwarnings('ignore')

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not available. Install with: pip install shap")

app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)

# ─────────────────────────────────────────────────────────────
# Load Model Artifacts
# ─────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')

def load_artifacts():
    try:
        model = joblib.load(os.path.join(MODEL_DIR, 'best_model.pkl'))
        scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
        feature_cols = joblib.load(os.path.join(MODEL_DIR, 'feature_cols.pkl'))
        label_encoders = joblib.load(os.path.join(MODEL_DIR, 'label_encoders.pkl'))
        dummy_cols = joblib.load(os.path.join(MODEL_DIR, 'dummy_cols.pkl'))
        multi_cols = joblib.load(os.path.join(MODEL_DIR, 'multi_cols.pkl'))
        numeric_cols_path = os.path.join(MODEL_DIR, 'numeric_cols.pkl')
        numeric_cols = joblib.load(numeric_cols_path) if os.path.exists(numeric_cols_path) else []
        print("[OK] All model artifacts loaded successfully.")
        return model, scaler, feature_cols, label_encoders, dummy_cols, multi_cols, numeric_cols
    except Exception as e:
        print(f"⚠️  Could not load model: {e}")
        return None, None, None, None, None, None, None

model, scaler, feature_cols, label_encoders, dummy_cols, multi_cols, numeric_cols = load_artifacts()

# ─────────────────────────────────────────────────────────────
# Helper: Preprocess a single input dict → DataFrame row
# ─────────────────────────────────────────────────────────────
def preprocess_input(data: dict) -> pd.DataFrame:
    """Convert raw form data into the feature vector expected by the model."""

    row = {}

    # Numeric fields (dataset-driven)
    for col in numeric_cols:
        try:
            row[col] = float(data.get(col, 0))
        except (TypeError, ValueError):
            row[col] = 0.0

    # Binary / low-cardinality fields via saved label encoders
    for field, le in label_encoders.items():
        val = data.get(field, '')
        if val in le.classes_:
            row[field] = le.transform([val])[0]
        else:
            row[field] = 0

    # One-hot encoded fields
    raw_multi = {col: data.get(col, '') for col in multi_cols}
    df_multi = pd.DataFrame([raw_multi])
    df_dummies = pd.get_dummies(df_multi, drop_first=False)

    # Align with training dummy columns
    for col in dummy_cols:
        if col not in df_dummies.columns:
            df_dummies[col] = 0
    df_dummies = df_dummies[dummy_cols]

    # Merge
    df_row = pd.DataFrame([row])
    df_full = pd.concat([df_row.reset_index(drop=True), df_dummies.reset_index(drop=True)], axis=1)

    # Align with full feature columns
    for col in feature_cols:
        if col not in df_full.columns:
            df_full[col] = 0
    df_full = df_full[feature_cols]

    return df_full


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict_page():
    return render_template('predict.html')


@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')


@app.route('/about')
def about():
    return render_template('about.html')


# ── API: Single Prediction ──────────────────────────────────
@app.route('/api/predict', methods=['POST'])
def api_predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Please run model/train_model.py first.'}), 503

    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data received'}), 400

        df_input = preprocess_input(data)

        # Logistic regression uses scaler
        from sklearn.linear_model import LogisticRegression
        if isinstance(model, LogisticRegression):
            X_scaled = scaler.transform(df_input)
            prob = model.predict_proba(X_scaled)[0]
        else:
            prob = model.predict_proba(df_input)[0]

        churn_prob = float(prob[1])
        no_churn_prob = float(prob[0])
        prediction = int(churn_prob >= 0.5)

        # Risk level
        if churn_prob < 0.3:
            risk = 'Low'
            risk_color = '#22c55e'
        elif churn_prob < 0.6:
            risk = 'Medium'
            risk_color = '#f59e0b'
        else:
            risk = 'High'
            risk_color = '#ef4444'

        # Key factors (if feature importances available)
        factors = []
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feat_series = pd.Series(importances, index=feature_cols)
            top_feats = feat_series.sort_values(ascending=False).head(5)
            for feat, imp in top_feats.items():
                val = df_input[feat].values[0] if feat in df_input.columns else 0
                factors.append({'feature': feat, 'importance': round(float(imp), 4), 'value': float(val)})

        # SHAP Explainability (if available and model supports it)
        shap_explanation = None
        if SHAP_AVAILABLE and hasattr(model, 'feature_importances_'):  # Tree-based models
            try:
                # Load a small background dataset for SHAP
                background_path = os.path.join(MODEL_DIR, 'background_data.pkl')
                if os.path.exists(background_path):
                    background_data = joblib.load(background_path)
                else:
                    # Sample from dataset
                    dataset_path = os.path.join(MODEL_DIR, 'dataset.csv')
                    if os.path.exists(dataset_path):
                        df_bg = pd.read_csv(dataset_path).sample(min(100, len(pd.read_csv(dataset_path))), random_state=42)
                        # Preprocess background data similarly
                        background_data = []  # Need to preprocess
                        # For simplicity, skip if not prepared
                        background_data = None

                if background_data is not None:
                    explainer = shap.TreeExplainer(model, background_data)
                    shap_values = explainer.shap_values(df_input)
                    if isinstance(shap_values, list):
                        shap_values = shap_values[1]  # For binary classification
                    shap_dict = dict(zip(feature_cols, shap_values[0]))
                    # Top contributing features
                    sorted_shap = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
                    shap_explanation = [{'feature': f, 'shap_value': round(float(v), 4)} for f, v in sorted_shap]
            except Exception as e:
                print(f"SHAP computation failed: {e}")
                shap_explanation = None

        response = {
            'prediction': prediction,
            'churn_probability': round(churn_prob * 100, 2),
            'no_churn_probability': round(no_churn_prob * 100, 2),
            'risk_level': risk,
            'risk_color': risk_color,
            'top_factors': factors,
            'label': 'Will Churn' if prediction == 1 else 'Will Not Churn'
        }
        if shap_explanation:
            response['shap_explanation'] = shap_explanation

        return jsonify(response)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── API: Model Metrics ─────────────────────────────────────
@app.route('/api/metrics', methods=['GET'])
def api_metrics():
    metrics_path = os.path.join(MODEL_DIR, 'model_metrics.json')
    if not os.path.exists(metrics_path):
        return jsonify({'error': 'Metrics not found. Train the model first.'}), 404

    with open(metrics_path) as f:
        metrics = json.load(f)
    return jsonify(metrics)


# ── API: Dataset Stats ─────────────────────────────────────
@app.route('/api/dataset-stats', methods=['GET'])
def api_dataset_stats():
    dataset_path = os.path.join(MODEL_DIR, 'dataset.csv')
    if not os.path.exists(dataset_path):
        return jsonify({'error': 'Dataset not found. Train the model first.'}), 404

    df = pd.read_csv(dataset_path)

    churn_col = 'Churn' if 'Churn' in df.columns else None
    if churn_col is None:
        return jsonify({'error': 'Target column Churn not found in dataset.'}), 400

    categorical_cols = [c for c in df.columns if c != churn_col and df[c].dtype == object]
    numeric_cols_df = [c for c in df.columns if c != churn_col and pd.api.types.is_numeric_dtype(df[c])]

    top_categorical = {c: df[c].value_counts().to_dict() for c in categorical_cols[:4]}
    churn_by_top = {c: df.groupby(c)[churn_col].mean().round(4).to_dict() for c in categorical_cols[:2]}
    numeric_avgs = {f'avg_{c}': round(float(df[c].mean()), 2) for c in numeric_cols_df[:4]}

    stats = {
        'total_customers': len(df),
        'churned': int(df[churn_col].sum()),
        'retained': int((df[churn_col] == 0).sum()),
        'churn_rate': round(df[churn_col].mean() * 100, 2),
        'categorical_distributions': top_categorical,
        'churn_by_category': churn_by_top,
        **numeric_avgs
    }
    return jsonify(stats)


# ── API: Batch Prediction (CSV upload simulation) ──────────
@app.route('/api/batch-predict', methods=['POST'])
def api_batch_predict():
    if model is None:
        return jsonify({'error': 'Model not loaded.'}), 503

    try:
        data = request.get_json()
        customers = data.get('customers', [])
        if not customers:
            return jsonify({'error': 'No customers provided'}), 400

        results = []
        for i, customer in enumerate(customers):
            df_input = preprocess_input(customer)
            from sklearn.linear_model import LogisticRegression
            if isinstance(model, LogisticRegression):
                prob = model.predict_proba(scaler.transform(df_input))[0]
            else:
                prob = model.predict_proba(df_input)[0]
            churn_prob = float(prob[1])
            results.append({
                'id': i + 1,
                'name': customer.get('name', f'Customer {i+1}'),
                'churn_probability': round(churn_prob * 100, 2),
                'prediction': int(churn_prob >= 0.5),
                'risk': 'High' if churn_prob >= 0.6 else ('Medium' if churn_prob >= 0.3 else 'Low')
            })

        return jsonify({'results': results, 'total': len(results)})

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── API: Batch Prediction from CSV Upload ──────────────────
@app.route('/api/batch-predict-csv', methods=['POST'])
def api_batch_predict_csv():
    if model is None:
        return jsonify({'error': 'Model not loaded.'}), 503

    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        df = pd.read_csv(file)
        results = []
        for i, row in df.iterrows():
            customer_data = row.to_dict()
            df_input = preprocess_input(customer_data)
            from sklearn.linear_model import LogisticRegression
            if isinstance(model, LogisticRegression):
                prob = model.predict_proba(scaler.transform(df_input))[0]
            else:
                prob = model.predict_proba(df_input)[0]
            churn_prob = float(prob[1])
            results.append({
                'id': i + 1,
                'churn_probability': round(churn_prob * 100, 2),
                'prediction': int(churn_prob >= 0.5),
                'risk': 'High' if churn_prob >= 0.6 else ('Medium' if churn_prob >= 0.3 else 'Low'),
                **customer_data  # Include original data
            })

        return jsonify({'results': results, 'total': len(results)})

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── Health check ─────────────────────────────────────────
@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'model_type': type(model).__name__ if model else None
    })


if __name__ == '__main__':
    app.run(debug=False, port=5000)
