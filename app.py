
import streamlit as st
import joblib
from preprocessing import preprocessing
from html import escape

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="SentimentAI | Analisis Sentimen",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CSS DESAIN
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Latar aplikasi dan teks utama */
.stApp {
    background-color: #F6F8F5 !important;
}
[data-testid="stHeader"] {
    background: transparent !important;
}
[data-testid="stMain"] {
    color: #183B32 !important;
}
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] p,
[data-testid="stMain"] li,
[data-testid="stMain"] label,
[data-testid="stMain"] strong,
[data-testid="stMain"] .stMarkdown {
    color: #183B32 !important;
    -webkit-text-fill-color: #183B32 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #183B32 !important;
}
[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
.sidebar-title {
    font-size: 25px;
    font-weight: 800;
    color: #FFFFFF !important;
    margin-bottom: 5px;
}
.sidebar-desc {
    color: #D1E3D9 !important;
    font-size: 13px;
    line-height: 1.6;
}

/* Judul dan subjudul */
.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #183B32 !important;
    margin-bottom: 5px;
}
.main-subtitle {
    color: #52665B !important;
    font-size: 15px;
    margin-bottom: 25px;
}
.section-title {
    color: #183B32 !important;
    font-size: 21px;
    font-weight: 700;
    margin: 20px 0 12px 0;
}

/* Banner selamat datang */
.hero {
    background: linear-gradient(120deg, #183B32, #28634E) !important;
    padding: 30px;
    border-radius: 18px;
    color: #FFFFFF !important;
    margin-bottom: 25px;
}
.hero h2,
.hero p,
.hero span {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
.hero h2 {
    font-size: 25px;
    margin-bottom: 8px;
}
.hero p {
    font-size: 15px;
    line-height: 1.7;
    margin-bottom: 0;
}

/* Kartu informasi */
.info-card {
    background-color: #FFFFFF !important;
    border: 1px solid #D5E0D8;
    border-radius: 15px;
    padding: 20px;
    height: 125px;
}
.info-label {
    color: #52665B !important;
    font-size: 13px;
}
.info-value {
    color: #183B32 !important;
    font-size: 25px;
    font-weight: 800;
    margin-top: 8px;
}

/* Hasil sentimen: kontras tinggi */
.result-card {
    background-color: #FFFFFF !important;
    border: 1px solid #D5E0D8;
    border-radius: 18px;
    padding: 25px;
    margin-top: 20px;
}
.positive {
    background-color: #176B39 !important;
    border: 1px solid #176B39;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    padding: 20px;
    border-radius: 14px;
    font-size: 23px;
    font-weight: 800;
    text-align: center;
}
.negative {
    background-color: #B42323 !important;
    border: 1px solid #B42323;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    padding: 20px;
    border-radius: 14px;
    font-size: 23px;
    font-weight: 800;
    text-align: center;
}

/* Input ulasan */
.stTextArea label,
.stSelectbox label {
    color: #183B32 !important;
    -webkit-text-fill-color: #183B32 !important;
    font-weight: 700 !important;
}
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #183B32 !important;
    -webkit-text-fill-color: #183B32 !important;
    border: 1px solid #A8BDB0 !important;
    border-radius: 10px !important;
    font-size: 16px !important;
    caret-color: #183B32 !important;
}
.stTextArea textarea::placeholder {
    color: #687A70 !important;
    -webkit-text-fill-color: #687A70 !important;
    opacity: 1 !important;
}

/* Dropdown contoh ulasan dan menu pilihan */
.stSelectbox [data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #183B32 !important;
    border-color: #A8BDB0 !important;
}
.stSelectbox [data-baseweb="select"] * {
    color: #183B32 !important;
    -webkit-text-fill-color: #183B32 !important;
}
[data-baseweb="popover"],
[data-baseweb="menu"],
[data-baseweb="menu"] * {
    background-color: #FFFFFF !important;
    color: #183B32 !important;
    -webkit-text-fill-color: #183B32 !important;
}

/* Keyakinan dan kategori */
[data-testid="stMetricLabel"] {
    color: #52665B !important;
    -webkit-text-fill-color: #52665B !important;
}
[data-testid="stMetricValue"] {
    color: #183B32 !important;
    -webkit-text-fill-color: #183B32 !important;
}

/* Kotak teks preprocessing */
.preprocessing-box {
    background-color: #EAF2EC !important;
    color: #183B32 !important;
    -webkit-text-fill-color: #183B32 !important;
    border: 1px solid #C8D9CC !important;
    padding: 16px;
    border-radius: 10px;
    font-size: 16px;
    font-weight: 600;
    line-height: 1.7;
    overflow-wrap: anywhere;
}

/* Peringatan */
[data-testid="stAlert"] {
    background-color: #FFF3D6 !important;
    border: 1px solid #E5C477 !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #6B4E16 !important;
    -webkit-text-fill-color: #6B4E16 !important;
}

/* Tombol */
.stButton > button {
    background-color: #24634B !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    min-height: 48px;
    font-weight: 700 !important;
}
.stButton > button:hover {
    background-color: #183B32 !important;
}
.stButton > button p,
.stButton > button span {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #52665B !important;
    font-size: 12px;
    padding: 30px 0 10px 0;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# MEMUAT MODEL
# ==========================================

@st.cache_resource
def memuat_model():
    model = joblib.load("models/sentiment_model.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    return model, vectorizer


model, vectorizer = memuat_model()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-title">📊 SentimentAI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-desc">'
        'Sistem analisis sentimen ulasan produk '
        'berbahasa Indonesia menggunakan Natural '
        'Language Processing.'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    menu = st.radio(
        "MENU NAVIGASI",
        ["Analisis Sentimen", "Tentang Aplikasi"]
    )

    st.divider()

    st.markdown("### INFORMASI MODEL")

    st.caption("Metode ekstraksi fitur")
    st.markdown("**TF-IDF**")

    st.caption("Algoritma klasifikasi")
    st.markdown("**Multinomial Naive Bayes**")

    st.caption("Dataset")
    st.markdown("**PRDECT-ID**")

    st.divider()

    st.markdown(
        "<small>Proyek Natural Language Processing</small>",
        unsafe_allow_html=True
    )


# ==========================================
# HALAMAN ANALISIS
# ==========================================

if menu == "Analisis Sentimen":

    st.markdown(
        '<div class="main-title">Analisis Sentimen</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-subtitle">'
        'Kenali opini pelanggan melalui analisis teks '
        'secara otomatis dan cepat.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero">
        <h2>Selamat Datang di SentimentAI 👋</h2>
        <p>
        Analisis ulasan produk untuk mengetahui apakah
        pelanggan memberikan tanggapan positif atau negatif.
        Masukkan ulasan dan biarkan sistem menganalisisnya.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Masukkan Ulasan Produk</div>',
        unsafe_allow_html=True
    )

    contoh = st.selectbox(
        "Pilih contoh ulasan (opsional)",
        [
            "Tulis ulasan sendiri",
            "Produknya sangat bagus dan pengiriman cepat.",
            "Barang rusak dan kualitasnya sangat buruk.",
            "Saya sangat puas dengan produk ini.",
            "Barang tidak sesuai deskripsi dan mengecewakan."
        ]
    )

    teks_awal = "" if contoh == "Tulis ulasan sendiri" else contoh

    ulasan = st.text_area(
        "Ulasan pelanggan",
        value=teks_awal,
        placeholder="Contoh: Produknya sangat bagus, kualitas memuaskan dan pengiriman cepat...",
        height=150
    )

    tombol = st.button(
        "🔍 Analisis Sentimen Sekarang",
        use_container_width=True
    )

    if tombol:

        if not ulasan.strip():
            st.warning("Silakan masukkan ulasan terlebih dahulu.")

        else:

            with st.spinner("Sistem sedang menganalisis ulasan..."):

                teks_bersih = preprocessing(ulasan)

                if not teks_bersih.strip():

                    st.warning(
                        "Ulasan tidak memiliki kata yang dapat dianalisis. "
                        "Silakan masukkan ulasan lain."
                    )

                else:

                    teks_tfidf = vectorizer.transform([teks_bersih])

                    hasil = model.predict(teks_tfidf)[0]

                    probabilitas = model.predict_proba(teks_tfidf)[0]

                    kelas = list(model.classes_)

                    indeks = kelas.index(hasil)

                    keyakinan = probabilitas[indeks] * 100

                    # HASIL ANALISIS

                    st.markdown(
                        '<div class="section-title">Hasil Analisis</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown('<div class="result-card">',
                                unsafe_allow_html=True)

                    if hasil == "Positive":

                        st.markdown(
                            '<div class="positive">'
                            '😊 SENTIMEN POSITIF'
                            '</div>',
                            unsafe_allow_html=True
                        )

                    else:

                        st.markdown(
                            '<div class="negative">'
                            '☹️ SENTIMEN NEGATIF'
                            '</div>',
                            unsafe_allow_html=True
                        )

                    st.write("")

                    kolom1, kolom2 = st.columns(2)

                    with kolom1:

                        st.metric(
                            "Tingkat Keyakinan",
                            f"{keyakinan:.2f}%"
                        )

                    with kolom2:

                        st.metric(
                            "Kategori Sentimen",
                            hasil
                        )

                    st.progress(float(keyakinan / 100))

                    st.markdown("**Teks setelah preprocessing:**")

                    st.markdown(
                        f'<div class="preprocessing-box">{escape(str(teks_bersih))}</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown('</div>', unsafe_allow_html=True)


# ==========================================
# HALAMAN TENTANG APLIKASI
# ==========================================

elif menu == "Tentang Aplikasi":

    st.markdown(
        '<div class="main-title">Tentang Aplikasi</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-subtitle">'
        'Informasi sistem analisis sentimen ulasan produk.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero">
        <h2>SentimentAI</h2>
        <p>
        Aplikasi klasifikasi sentimen yang menggunakan
        teknologi Natural Language Processing untuk
        menganalisis ulasan produk berbahasa Indonesia.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Teknologi yang Digunakan")

    st.markdown("""
    - **Python** — bahasa pemrograman.
    - **Streamlit** — antarmuka aplikasi web.
    - **Sastrawi** — stemming bahasa Indonesia.
    - **TF-IDF** — ekstraksi fitur teks.
    - **Multinomial Naive Bayes** — klasifikasi sentimen.
    - **Scikit-learn** — pemodelan dan evaluasi.
    """)

    st.markdown("### Tahapan Sistem")

    st.markdown("""
    1. Pengguna memasukkan ulasan produk.
    2. Sistem melakukan preprocessing teks.
    3. Teks diubah menjadi fitur TF-IDF.
    4. Model Naive Bayes melakukan prediksi.
    5. Sistem menampilkan hasil sentimen.
    """)

    st.markdown("### Performa Model")

    st.metric("Akurasi Pengujian", "92,93%")

    st.caption(
        "Nilai akurasi berdasarkan pengujian pada "
        "1.061 data testing."
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    © 2026 SentimentAI | Analisis Sentimen Ulasan Produk Indonesia
    <br>
    Natural Language Processing — TF-IDF & Multinomial Naive Bayes
</div>
""", unsafe_allow_html=True)
