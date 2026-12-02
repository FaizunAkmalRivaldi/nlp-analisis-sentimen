
import pandas as pd
import os
import glob

# Mencari file CSV di folder dataset
files = glob.glob("dataset/*.csv")

if not files:
    print("File CSV tidak ditemukan di folder dataset!")
else:
    file_path = files[0]

    print("File dataset:", os.path.basename(file_path))

    df = pd.read_csv(file_path)

    print("\nUkuran dataset:")
    print(df.shape)

    print("\nNama kolom:")
    print(df.columns.tolist())

    print("\nContoh 5 data:")
    print(df.head())

    print("\nInformasi dataset:")
    df.info()