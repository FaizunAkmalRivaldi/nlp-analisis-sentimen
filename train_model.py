
import os
import pandas as pd
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# =====================================
# 1. MEMBACA DATASET HASIL PREPROCESSING
# =====================================

print("=== MEMBACA DATASET BERSIH ===")

df = pd.read_csv("dataset/dataset_clean.csv")

print("Jumlah data:", len(df))


# =====================================
# 2. MENYIAPKAN DATA
# =====================================

df = df.dropna(subset=["clean_text", "Sentiment"]).copy()

X = df["clean_text"].astype(str)
y = df["Sentiment"].astype(str)

print("Jumlah data akhir:", len(df))


# =====================================
# 3. MEMISAHKAN DATA
# =====================================

print("\n=== PEMBAGIAN DATA ===")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Data training:", len(X_train))
print("Data testing:", len(X_test))


# =====================================
# 4. TF-IDF
# =====================================

print("\n=== PROSES TF-IDF ===")

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_features=10000
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Jumlah fitur:", len(vectorizer.get_feature_names_out()))
print("Matriks training:", X_train_tfidf.shape)
print("Matriks testing:", X_test_tfidf.shape)


# =====================================
# 5. TRAINING NAIVE BAYES
# =====================================

print("\n=== TRAINING NAIVE BAYES ===")

model = MultinomialNB(alpha=1.0)

model.fit(X_train_tfidf, y_train)

print("Training model berhasil!")


# =====================================
# 6. EVALUASI MODEL
# =====================================

print("\n=== EVALUASI MODEL ===")

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

report = classification_report(
    y_test,
    y_pred,
    labels=["Negative", "Positive"],
    zero_division=0
)

print(report)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Negative", "Positive"]
)

print("\nConfusion Matrix:")
print(cm)


# =====================================
# 7. MENYIMPAN MODEL
# =====================================

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

joblib.dump(model, "models/sentiment_model.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("\nModel berhasil disimpan!")


# =====================================
# 8. MENYIMPAN HASIL EVALUASI
# =====================================

with open(
    "outputs/classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")
    file.write(report)
    file.write("\nConfusion Matrix:\n")
    file.write(str(cm))


# =====================================
# 9. VISUALISASI CONFUSION MATRIX
# =====================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "Positive"]
)

disp.plot(cmap="Blues", values_format="d")

plt.title("Confusion Matrix - Naive Bayes")
plt.tight_layout()

plt.savefig(
    "outputs/confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nEvaluasi berhasil disimpan.")
print("=== SEMUA PROSES SELESAI ===")
