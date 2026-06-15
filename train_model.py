# =========================================================
# SISTEM PREDIKSI RISIKO DIABETES - RANDOM FOREST
# Training & Evaluasi Model
# =========================================================

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)
from sklearn.neighbors import NearestNeighbors
import joblib


def simple_smote(X, y, k=5, random_state=42):
    """Implementasi sederhana SMOTE (tanpa library imblearn).
    Menyeimbangkan kelas minoritas dengan membuat sampel sintetis
    di antara titik minoritas dan tetangga terdekatnya."""
    rng = np.random.RandomState(random_state)
    X = np.asarray(X)
    y = np.asarray(y)

    classes, counts = np.unique(y, return_counts=True)
    majority_count = counts.max()

    X_resampled = [X]
    y_resampled = [y]

    for cls, cnt in zip(classes, counts):
        n_needed = majority_count - cnt
        if n_needed <= 0:
            continue

        X_cls = X[y == cls]
        n_neighbors = min(k, len(X_cls) - 1)
        if n_neighbors < 1:
            # Tidak cukup sampel untuk cari tetangga -> duplikasi saja
            idx = rng.randint(0, len(X_cls), n_needed)
            X_resampled.append(X_cls[idx])
            y_resampled.append(np.full(n_needed, cls))
            continue

        nn = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(X_cls)
        synthetic = []
        for _ in range(n_needed):
            i = rng.randint(0, len(X_cls))
            neighbors = nn.kneighbors(X_cls[i].reshape(1, -1), return_distance=False)[0][1:]
            j = neighbors[rng.randint(0, len(neighbors))]
            gap = rng.rand()
            new_sample = X_cls[i] + gap * (X_cls[j] - X_cls[i])
            synthetic.append(new_sample)

        X_resampled.append(np.array(synthetic))
        y_resampled.append(np.full(n_needed, cls))

    return np.vstack(X_resampled), np.concatenate(y_resampled)

# =========================================================
# 1. LOAD DATASET
# =========================================================
# Dataset: Pima Indians Diabetes Database (Kaggle/UCI)
# Kolom: Pregnancies, Glucose, BloodPressure, SkinThickness,
#        Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome
df = pd.read_csv("diabetes.csv")
df.columns = df.columns.str.strip()

print("Jumlah data:", df.shape)
print(df.head())

# =========================================================
# 2. INFO DATASET
# =========================================================
print("\nDistribusi kelas keseluruhan:")
print(df["Outcome"].value_counts())

# =========================================================
# 3. SPLIT DATASET
# =========================================================
feature_names = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

X = df[feature_names]
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================================================
# 4. TERAPKAN SMOTE (mengatasi data tidak seimbang)
# =========================================================
print("\nDistribusi sebelum SMOTE:")
print(y_train.value_counts())

X_train_resampled, y_train_resampled = simple_smote(X_train.values, y_train.values)

print("\nDistribusi setelah SMOTE:")
print(pd.Series(y_train_resampled).value_counts())

# Visualisasi sebelum & sesudah SMOTE
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sns.countplot(x=y_train, ax=axes[0])
axes[0].set_title("Distribusi Sebelum SMOTE")
axes[0].set_xlabel("Outcome (0 = Tidak, 1 = Ya)")

sns.countplot(x=y_train_resampled, ax=axes[1])
axes[1].set_title("Distribusi Setelah SMOTE")
axes[1].set_xlabel("Outcome (0 = Tidak, 1 = Ya)")

plt.tight_layout()
plt.savefig("dist_before_after_smote.png", dpi=120)
plt.close()

# =========================================================
# 5. SCALING SETELAH SMOTE
# =========================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_resampled)
X_test_scaled = scaler.transform(X_test)

# =========================================================
# 6. TRAIN MODEL RANDOM FOREST
# =========================================================
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train_scaled, y_train_resampled)

# =========================================================
# 7. PREDIKSI DATA TEST
# =========================================================
y_pred = rf.predict(X_test_scaled)
y_proba = rf.predict_proba(X_test_scaled)[:, 1]

# =========================================================
# 8. EVALUASI MODEL
# =========================================================
acc = accuracy_score(y_test, y_pred)
print("\n🎯 Akurasi:", acc)
print("\n🧾 Classification Report:\n",
      classification_report(y_test, y_pred, target_names=["Tidak Diabetes", "Diabetes"]))

auc = roc_auc_score(y_test, y_proba)
print("📈 AUC Score:", auc)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu",
            xticklabels=["Tidak Diabetes", "Diabetes"],
            yticklabels=["Tidak Diabetes", "Diabetes"])
plt.title("Confusion Matrix")
plt.xlabel("Prediksi")
plt.ylabel("Aktual")
plt.savefig("confusion_matrix.png")
plt.close()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, color="blue", label=f"ROC (AUC = {auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Random Forest")
plt.legend()
plt.grid()
plt.savefig("roc_curve.png")
plt.close()

# =========================================================
# 9. FEATURE IMPORTANCE
# =========================================================
importances = rf.feature_importances_
plt.figure(figsize=(7, 5))
sns.barplot(x=importances, y=feature_names)
plt.title("Feature Importance - Random Forest")
plt.xlabel("Tingkat Pentingnya Fitur")
plt.ylabel("Fitur")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

# =========================================================
# 10. SIMPAN MODEL & SCALER
# =========================================================
joblib.dump(rf, "model/random_forest_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(feature_names, "model/feature_names.pkl")

print("\n✅ Model, scaler, dan feature_names berhasil disimpan ke folder 'model/'.")
