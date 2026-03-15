"""
train_model.py
Load heart.csv → preprocess → train RandomForest → evaluate → save model.pkl
Run: python train_model.py
"""
import os
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

# ── 1. Load ──────────────────────────────────────────────────────────────────
df = pd.read_csv('heart.csv')
print(f"Dataset shape: {df.shape}")

# ── 2. Clean ─────────────────────────────────────────────────────────────────
df.drop_duplicates(inplace=True)
for col in df.select_dtypes(include=[np.number]).columns:
    df[col].fillna(df[col].median(), inplace=True)

print(f"After cleaning: {df.shape}")
print(f"Target distribution:\n{df['target'].value_counts()}\n")

# ── 3. Feature selection ─────────────────────────────────────────────────────
FEATURES = ['age', 'sex', 'cp', 'trestbps', 'chol', 'thalach']
X = df[FEATURES]
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ── 4. Train ─────────────────────────────────────────────────────────────────
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    class_weight='balanced'
)
model.fit(X_train, y_train)

# ── 5. Evaluate ──────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred) * 100

print(f"Model Accuracy: {acc:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Low Risk', 'High Risk']))

# Confusion matrix plot (saved to static/)
os.makedirs('static', exist_ok=True)
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn',
            xticklabels=['Low Risk', 'High Risk'],
            yticklabels=['Low Risk', 'High Risk'], ax=ax)
ax.set_xlabel('Predicted', fontsize=12)
ax.set_ylabel('Actual', fontsize=12)
ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('static/confusion_matrix.png', dpi=120)
plt.close()
print("Confusion matrix saved -> static/confusion_matrix.png")

# Feature importance plot
fig2, ax2 = plt.subplots(figsize=(7, 4))
importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
importances.plot(kind='barh', color='steelblue', ax=ax2)
ax2.set_title('Feature Importances', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('static/feature_importance.png', dpi=120)
plt.close()
print("Feature importance saved -> static/feature_importance.png")

# ── 6. Save model ────────────────────────────────────────────────────────────
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("\nmodel.pkl saved successfully!")
