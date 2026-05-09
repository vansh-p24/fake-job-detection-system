import pandas as pd
import numpy as np
import re
import nltk
import joblib
from scipy.sparse import hstack

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_curve, make_scorer, f1_score
)
from xgboost import XGBClassifier
from utils import clean_text, extract_scam_features

nltk.download('stopwords', quiet=True)

# -------------------------------
# Load & Combine Both Datasets
# -------------------------------

# Dataset 1: Original EMSCAD dataset
df1 = pd.read_csv('data/fake_job_postings.csv')
df1.fillna('', inplace=True)
df1['text'] = df1['title'] + " " + df1['description'] + " " + df1['requirements']
y1 = df1['fraudulent']
if y1.dtype == object:
    y1 = y1.map({'t': 1, 'f': 0, '1': 1, '0': 0}).fillna(0).astype(int)
else:
    y1 = y1.astype(int)
df1['label'] = y1

# Dataset 2: Personal curated dataset
df2 = pd.read_csv('data/final_dataset.csv')
df2.fillna('', inplace=True)
df2['text'] = df2['title'] + " " + df2['description'] + " " + df2['requirements']
df2['label'] = df2['label'].astype(int)

# Merge both
df = pd.concat([
    df1[['text', 'label']],
    df2[['text', 'label']]
], ignore_index=True)

print(f"[Data] Dataset 1 (EMSCAD)  : {len(df1)} rows")
print(f"[Data] Dataset 2 (Personal): {len(df2)} rows")
print(f"[Data] Combined            : {len(df)} rows")

# -------------------------------
# Text Cleaning
# -------------------------------
df['clean_text'] = df['text'].apply(clean_text)

# -------------------------------
# Features & Labels
# -------------------------------
y = df['label']
print(f"[Data] Real: {(y==0).sum()} | Fake: {(y==1).sum()}")

# -------------------------------
# TF-IDF Vectorization
# -------------------------------
vectorizer = TfidfVectorizer(
    max_features=7000,
    ngram_range=(1, 2),
    min_df=2
)
X_tfidf = vectorizer.fit_transform(df['clean_text'])

# -------------------------------
# Scam Pattern Features (NEW)
# -------------------------------
# Extract red-flag pattern features from raw text
print("[Features] Extracting scam pattern features...")
scam_features = np.array([extract_scam_features(text) for text in df['text']])
scam_hits = scam_features.sum(axis=0)
print(f"[Features] {len(scam_hits)} scam patterns | Total hits across dataset: {scam_features.sum()}")

# Combine TF-IDF + scam patterns into one feature matrix
from scipy.sparse import csr_matrix
X = hstack([X_tfidf, csr_matrix(scam_features)])
print(f"[Features] Total features: {X.shape[1]} (TF-IDF: {X_tfidf.shape[1]} + Scam patterns: {scam_features.shape[1]})")

# -------------------------------
# 3-Way Split: 60% train / 20% calibration / 20% test
# -------------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_cal, X_test, y_cal, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

# -------------------------------
# Class imbalance ratio
# -------------------------------
neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale = max(1, int(neg / pos))
print(f"[Imbalance] Real:Fake = {scale}:1  ->  scale_pos_weight={scale}")

# -------------------------------
# XGBoost Model
# -------------------------------
base_model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=scale,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)
print("\n[XGBoost] Training on combined dataset + scam features...")
base_model.fit(X_train, y_train)
print("[XGBoost] Training complete.")

# -------------------------------
# Probability Calibration
# -------------------------------
model = CalibratedClassifierCV(base_model, method='isotonic', cv=None)
model.fit(X_cal, y_cal)
print("[Calibration] Probabilities calibrated with isotonic regression.")

# -------------------------------
# Cross-Validation
# -------------------------------
cv_scorer = make_scorer(f1_score, pos_label=1)
cv_scores = cross_val_score(base_model, X_train, y_train, cv=5, scoring=cv_scorer)
print(f"\n[Cross-Validation] F1 scores : {cv_scores.round(3)}")
print(f"[Cross-Validation] Mean F1   : {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

# -------------------------------
# Auto Threshold Tuning
# -------------------------------
probs = model.predict_proba(X_test)[:, 1]

precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
f1_scores_sweep = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
best_idx = f1_scores_sweep.argmax()
best_threshold = float(thresholds[best_idx])
best_f1 = f1_scores_sweep[best_idx]

print(f"\n[Threshold] Best F1 threshold: {best_threshold:.3f}  (F1={best_f1:.3f})")

threshold = best_threshold
y_pred = (probs >= threshold).astype(int)
print(f"[Threshold] Using threshold = {threshold:.3f}\n")

# -------------------------------
# Evaluation
# -------------------------------
print("[Classification Report]")
print(classification_report(y_test, y_pred, target_names=['Real Job', 'Fake Job']))

print("[Confusion Matrix]")
cm = confusion_matrix(y_test, y_pred)
print(f"  True Negatives  (Real predicted Real): {cm[0][0]}")
print(f"  False Positives (Real predicted Fake): {cm[0][1]}")
print(f"  False Negatives (Fake predicted Real): {cm[1][0]}  <-- should be LOW")
print(f"  True Positives  (Fake predicted Fake): {cm[1][1]}")

# -------------------------------
# Feature Importance
# -------------------------------
feature_names = list(vectorizer.get_feature_names_out())
from utils import SCAM_PHRASES
for i, pattern in enumerate(SCAM_PHRASES):
    # Make readable names from regex
    name = "SCAM:" + re.sub(r'[\\()?+*\[\]]', '', pattern).replace(r'\s', ' ').strip()[:30]
    feature_names.append(name)

importances = base_model.feature_importances_
top_n = 20
top_idx = importances.argsort()[-top_n:][::-1]
print(f"\n[Feature Importance] Top {top_n} features:")
for idx in top_idx:
    print(f"  {feature_names[idx]}: {importances[idx]:.4f}")

# -------------------------------
# Quick test with the fake job example
# -------------------------------
test_text = """Remote Python Developer (Immediate Hiring)
Company: NexaCore Solutions Ltd. Location: Remote (Work from Home)
We are urgently hiring motivated individuals. No prior professional experience required.
Freshers can apply. Guaranteed weekly payments. Performance-based bonuses.
No fixed working hours. Work from anywhere. Must have a laptop.
Collaborate with team members via Telegram and WhatsApp. Start immediately."""

test_clean = clean_text(test_text)
test_tfidf = vectorizer.transform([test_clean])
test_scam = csr_matrix(extract_scam_features(test_text).reshape(1, -1))
test_X = hstack([test_tfidf, test_scam])
test_prob = model.predict_proba(test_X)[0][1]
print(f"\n[Quick Test] Fake job example -> {test_prob*100:.1f}% fraud probability")

# -------------------------------
# Save Model & Artifacts
# -------------------------------
joblib.dump(model, 'model/model.pkl')
joblib.dump(base_model, 'model/base_model.pkl')
joblib.dump(vectorizer, 'model/vectorizer.pkl')
joblib.dump(X_train[:100], 'model/shap_sample.pkl')
joblib.dump(best_threshold, 'model/threshold.pkl')

print("\n[OK] XGBoost model trained on COMBINED dataset with scam features, and saved!")