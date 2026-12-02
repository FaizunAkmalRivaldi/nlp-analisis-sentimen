
import pandas as pd

df = pd.read_csv("dataset/PRDECT-ID Dataset.csv")

print("Jumlah masing-masing sentimen:")
print(df["Sentiment"].value_counts())

print("\nPersentase sentimen:")
print(df["Sentiment"].value_counts(normalize=True) * 100)

print("\nContoh ulasan dan label:")
print(df[["Customer Review", "Sentiment"]].head(10))

print("\nJumlah data duplikat:")
print(df.duplicated(
    subset=["Customer Review", "Sentiment"]
).sum())