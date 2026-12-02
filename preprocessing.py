
import re
import string
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Membuat stemmer bahasa Indonesia
stemmer = StemmerFactory().create_stemmer()

# Mengambil daftar stopword bahasa Indonesia
stop_factory = StopWordRemoverFactory()
stopwords = set(stop_factory.get_stop_words())

# Kata negasi harus dipertahankan karena memengaruhi sentimen
negasi = {"tidak", "bukan", "belum", "jangan", "kurang"}
stopwords = stopwords - negasi

def preprocessing(text):
    if not isinstance(text, str):
        return ""

    # 1. Case folding
    text = text.lower()

    # 2. Menghapus URL
    text = re.sub(r"http\S+|www\S+", " ", text)

    # 3. Menghapus angka
    text = re.sub(r"\d+", " ", text)

    # 4. Menghapus tanda baca
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # 5. Menghapus karakter selain huruf
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # 6. Menghapus spasi berlebihan
    text = re.sub(r"\s+", " ", text).strip()

    # 7. Tokenisasi
    tokens = text.split()

    # 8. Stopword removal
    tokens = [
        word for word in tokens
        if word not in stopwords
    ]

    # 9. Stemming bahasa Indonesia
    tokens = [
        stemmer.stem(word) for word in tokens
    ]

    return " ".join(tokens)

# Pengujian preprocessing
if __name__ == "__main__":
    contoh = "Produknya sangat bagus, tetapi pengiriman tidak cepat!"

    print("Teks asli:")
    print(contoh)

    print("\nHasil preprocessing:")
    print(preprocessing(contoh))