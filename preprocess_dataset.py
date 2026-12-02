
import pandas as pd
from tqdm import tqdm
from preprocessing import preprocessing

print("=== MEMBACA DATASET ===")

df = pd.read_csv("dataset/PRDECT-ID Dataset.csv")

print("Jumlah data awal:", len(df))

# Mengambil kolom yang dibutuhkan
df = df[["Customer Review", "Sentiment"]].dropna().copy()

# Membersihkan label
df["Customer Review"] = df["Customer Review"].astype(str).str.strip()
df["Sentiment"] = df["Sentiment"].astype(str).str.strip().str.capitalize()

# Menghapus duplikat
df = df.drop_duplicates(
    subset=["Customer Review", "Sentiment"]
).copy()

print("Jumlah data setelah menghapus duplikat:", len(df))

# Preprocessing
print("\n=== PREPROCESSING DATA ===")

tqdm.pandas(desc="Memproses ulasan")

df["clean_text"] = df["Customer Review"].progress_apply(preprocessing)

# Menghapus hasil kosong
df = df[df["clean_text"].str.strip() != ""].copy()

# Menyimpan dataset bersih
df.to_csv("dataset/dataset_clean.csv", index=False)

print("\nPreprocessing selesai!")
print("Jumlah data akhir:", len(df))
print("Dataset berhasil disimpan di dataset/dataset_clean.csv")
