
import streamlit as st
import joblib
from preprocessing import preprocessing

# =====================================
# KONFIGURASI HALAMAN
# =====================================

st.set_page_config(
    page_title="Analisis Sentimen Ulasan Produk",
    page_icon="📊",
    layout="centered"
)

# =====================================
# MEMUAT MODEL
# =====================================

@st.cache_resource
def memuat_model():
    model = joblib.load("models/sentiment_model.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    return model, vectorizer

model, vectorizer = memuat_model()

# =====================================
# TAMPILAN APLIKASI
# =====================================

st.title("📊 Analisis Sentimen Ulasan Produk")
st.subheader("Analisis Sentimen Ulasan Produk Indonesia")

st.write(
    "Aplikasi ini digunakan untuk mengklasifikasikan "
    "ulasan produk ke dalam kategori positif atau negatif "
    "menggunakan metode TF-IDF dan Naive Bayes."
)

st.divider()

st.header("Masukkan Ulasan Produk")

ulasan = st.text_area(
    "Tuliskan ulasan produk di bawah ini:",
    placeholder="Contoh: Produknya sangat bagus dan pengiriman cepat...",
    height=150
)

if st.button("Analisis Sentimen", use_container_width=True):

    if not ulasan.strip():
        st.warning("Silakan masukkan ulasan terlebih dahulu.")

    else:
        with st.spinner("Sedang menganalisis ulasan..."):

            # Preprocessing teks
            teks_bersih = preprocessing(ulasan)

            if not teks_bersih.strip():
                st.warning(
                    "Ulasan tidak memiliki kata yang dapat dianalisis. "
                    "Silakan masukkan ulasan lain."
                )
            else:
                # Mengubah teks menjadi TF-IDF
                teks_tfidf = vectorizer.transform([teks_bersih])

                # Prediksi sentimen
                hasil = model.predict(teks_tfidf)[0]

                # Menghitung probabilitas prediksi
                probabilitas = model.predict_proba(teks_tfidf)[0]
                indeks = list(model.classes_).index(hasil)
                keyakinan = probabilitas[indeks] * 100

                st.divider()
                st.header("Hasil Analisis")

                if hasil == "Positive":
                    st.success("Sentimen Positif 😊")
                else:
                    st.error("Sentimen Negatif ☹️")

                st.metric(
                    "Tingkat Keyakinan Prediksi",
                    f"{keyakinan:.2f}%"
                )

                st.write("**Teks setelah preprocessing:**")
                st.info(teks_bersih)

st.divider()

# =====================================
# INFORMASI MODEL
# =====================================

st.header("Informasi Model")

kolom1, kolom2 = st.columns(2)

with kolom1:
    st.metric("Akurasi Model", "92,93%")

with kolom2:
    st.metric("Metode", "Naive Bayes")

st.caption(
    "Proyek Pengolahan Bahasa Alami (Natural Language Processing)"
)
