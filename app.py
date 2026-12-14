import re
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(
    page_title="Prediksi Kategori Mobil Rental — Random Forest",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ======================== CUSTOM CSS MAKEOVER ========================
st.markdown(
    """
    <style>
    /* Layout utama lebih lega dan bersih */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }

    /* Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, #0F3557 0%, #1E5A8A 60%, #2563EB 100%);
        padding: 1.8rem 2.2rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 25px rgba(15, 53, 87, 0.16);
    }
    .hero-tag {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.4px;
        margin-bottom: 0.7rem;
    }
    .hero-title {
        font-size: 1.95rem;
        font-weight: 800;
        margin: 0 0 0.45rem 0;
        line-height: 1.2;
        color: #FFFFFF;
    }
    .hero-sub {
        font-size: 0.96rem;
        color: rgba(255, 255, 255, 0.92);
        margin: 0 0 1rem 0;
        line-height: 1.5;
    }
    .hero-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
        font-size: 0.82rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.14);
        padding: 0.28rem 0.75rem;
        border-radius: 8px;
        color: #F8FAFC;
    }

    /* Kartu KPI */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.05rem 1.2rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.48rem;
        font-weight: 800;
        color: #0F3557;
        line-height: 1.2;
    }
    .kpi-note {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.25rem;
    }

    /* Kartu Hasil Prediksi */
    .result-card {
        border-radius: 16px;
        padding: 1.4rem 1.5rem;
        color: #0F172A;
        margin-bottom: 1rem;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
    }
    .result-badge {
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 700;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.5rem;
    }
    .result-class {
        font-size: 2rem;
        font-weight: 800;
        margin: 0.1rem 0 0.4rem 0;
        line-height: 1.15;
    }
    .result-desc {
        font-size: 0.92rem;
        color: #334155;
        margin: 0;
        line-height: 1.5;
    }

    /* Section Header */
    .sec-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #0F3557;
        margin: 0.4rem 0 0.65rem 0;
    }

    /* Styling Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background-color: #FFFFFF;
        padding: 0.35rem;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 0.55rem 1.15rem;
        font-weight: 600;
        color: #475569;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0F3557 !important;
        color: #FFFFFF !important;
    }

    /* Styling Form & Buttons */
    div[data-testid="stForm"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.25rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.15s ease;
    }

    /* Footer */
    .app-footer {
        text-align: center;
        color: #64748B;
        font-size: 0.82rem;
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #E2E8F0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

RATING_COLS = [
    "average", "cleanliness", "condition", "dropoff_time",
    "efficiency", "location", "pickup_time", "value_for_money"
]

COUNTRY_LABELS = {
    "ES": "Spanyol (ES)",
    "PT": "Portugal (PT)",
    "IT": "Italia (IT)",
    "DE": "Jerman (DE)",
    "FR": "Prancis (FR)",
    "GB": "Inggris (GB)",
    "NL": "Belanda (NL)",
    "CH": "Swiss (CH)",
    "IE": "Irlandia (IE)",
    "DK": "Denmark (DK)",
    "TR": "Turki (TR)",
}

CLASS_ORDER = [
    "Mini", "Economy", "Compact", "Intermediate",
    "Standard", "Full-size", "Premium", "Luxury"
]

# (bg, border, badge_bg, badge_text, tier_label, desc)
CLASS_STYLE = {
    "Mini": (
        "#ECFDF5", "#6EE7B7", "#059669", "#FFFFFF", "Segmen Ekonomis",
        "Mobil kota berukuran paling ringkas & hemat (umumnya 4 kursi, 2–4 pintu, transmisi manual, tarif paling ekonomis)."
    ),
    "Economy": (
        "#F0FDF4", "#86EFAC", "#16A34A", "#FFFFFF", "Segmen Ekonomis",
        "Mobil kecil hemat bahan bakar dengan tarif sewa terjangkau untuk perjalanan singkat."
    ),
    "Compact": (
        "#EFF6FF", "#93C5FD", "#1D4ED8", "#FFFFFF", "Segmen Populer (Mayoritas)",
        "Kategori yang paling mendominasi pasar penawaran (5 kursi, 4–5 pintu, serbaguna untuk kebutuhan harian)."
    ),
    "Intermediate": (
        "#F0F9FF", "#7DD3FC", "#0284C7", "#FFFFFF", "Segmen Menengah",
        "Mobil kelas menengah dengan ruang kabin dan bagasi yang lebih lega dibanding Compact."
    ),
    "Standard": (
        "#F5F3FF", "#C4B5FD", "#6D28D9", "#FFFFFF", "Segmen Menengah-Atas",
        "Mobil standar berukuran nyaman untuk perjalanan antarkota maupun keluarga."
    ),
    "Full-size": (
        "#FAF5FF", "#D8B4FE", "#7E22CE", "#FFFFFF", "Segmen Ukuran Penuh",
        "Mobil berukuran penuh dengan kabin luas; rentang harganya sering beririsan dengan kelas Premium."
    ),
    "Premium": (
        "#FFF7ED", "#FDBA74", "#EA580C", "#FFFFFF", "Segmen Atas",
        "Mobil kelas premium yang mayoritas bertransmisi otomatis dari merek papan atas."
    ),
    "Luxury": (
        "#FEFCE8", "#FDE047", "#CA8A04", "#FFFFFF", "Segmen Mewah",
        "Mobil mewah kelas tertinggi pada pemodelan utama dengan tarif sewa paling tinggi."
    ),
}


def angka_terbesar(x):
    angka = re.findall(r"\d+", str(x))
    return max(map(int, angka)) if angka else np.nan


def parse_mileage(teks):
    t = str(teks).lower()
    if "unlimited" in t:
        return 1, 0.0
    m = re.search(r"\d[\d.,]*", t)
    if not m:
        return 0, np.nan
    nilai = float(m.group().replace(",", ""))
    if "mile" in t and "km" not in t:
        nilai *= 1.609344
    return 0, nilai


@st.cache_resource(show_spinner="Memuat dataset & melatih model Random Forest...")
def load_and_train():
    df = pd.read_csv("car rental sample.csv")
    df_clean = df.copy()

    # 1. Hapus kolom konstan & redundan
    kolom_konstan = [c for c in df_clean.columns if df_clean[c].nunique(dropna=True) <= 1]
    kolom_buang = [
        "product_id", "tid", "supplier_address", "setup_prams",
        "deposit_price", "drive_away_price", "airport_iata", "city", "average_text"
    ]
    kolom_buang = [c for c in kolom_buang if c in df_clean.columns and c not in kolom_konstan]
    df_clean = df_clean.drop(columns=kolom_konstan + kolom_buang)

    # 2. Tangani skor penilaian 0 -> NaN + rating_missing
    mask_nol = (df_clean[RATING_COLS] == 0).all(axis=1)
    df_clean["rating_missing"] = mask_nol.astype(int)
    df_clean.loc[mask_nol, RATING_COLS] = np.nan

    # 3. Parsing doors, seats, teks
    for kol in ["doors", "seats"]:
        df_clean[kol] = df_clean[kol].apply(angka_terbesar).astype(int)
    for kol in df_clean.select_dtypes("object").columns:
        df_clean[kol] = df_clean[kol].str.strip()

    # 4. Rekayasa fitur
    hasil_m = df_clean["mileage"].apply(parse_mileage)
    df_fe = df_clean.copy()
    df_fe["mileage_unlimited"] = [h[0] for h in hasil_m]
    df_fe["mileage_km"] = [h[1] for h in hasil_m]
    df_fe["is_automatic"] = (df_fe["transmission"].str.lower() == "automatic").astype(int)
    df_fe["aircon"] = df_fe["aircon"].astype(int)
    df_fe["log_price"] = np.log(df_fe["price"])
    df_fe["supplier_airport"] = df_fe["supplier_name"] + " | " + df_fe["airport"]

    # 5. Sisihkan kelas Special
    df_special = df_fe[df_fe["group"] == "Special"].copy()
    df_main = df_fe[df_fe["group"] != "Special"].reset_index(drop=True)

    # 6. Pembagian data 80:20 StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    idx_latih, idx_uji = next(
        sgkf.split(df_main, df_main["group"], groups=df_main["supplier_airport"])
    )
    latih = df_main.iloc[idx_latih].copy()
    uji = df_main.iloc[idx_uji].copy()

    # Imputasi & standardisasi harga hanya dari data latih
    medians = latih[RATING_COLS].median()
    latih[RATING_COLS] = latih[RATING_COLS].fillna(medians)
    uji[RATING_COLS] = uji[RATING_COLS].fillna(medians)

    price_stats = latih.groupby("currency")["log_price"].agg(["mean", "std"])
    g_mean = float(latih["log_price"].mean())
    g_std = float(latih["log_price"].std())

    def harga_z(d):
        m = d["currency"].map(price_stats["mean"]).fillna(g_mean)
        s = d["currency"].map(price_stats["std"]).fillna(g_std).replace(0, g_std)
        return (d["log_price"] - m) / s

    latih["price_z"] = harga_z(latih)
    uji["price_z"] = harga_z(uji)

    kat = ["supplier_loction_type", "country"]
    buang = [
        "price", "log_price", "currency", "product_name", "supplier_name",
        "supplier_airport", "airport", "transmission", "mileage", "group"
    ]
    X_latih = pd.get_dummies(latih.drop(columns=buang), columns=kat, dtype=int)
    X_uji = pd.get_dummies(uji.drop(columns=buang), columns=kat, dtype=int)
    X_uji = X_uji.reindex(columns=X_latih.columns, fill_value=0)

    le = LabelEncoder().fit(latih["group"])
    y_latih = le.transform(latih["group"])
    y_uji = le.transform(uji["group"])
    nama_kelas = list(le.classes_)

    models = {
        "Baseline (Kelas Mayoritas)": DummyClassifier(strategy="most_frequent"),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42
        ),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "Random Forest (Model Utama)": RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=1,
            class_weight=None, random_state=42, n_jobs=-1
        ),
    }

    eval_rows = []
    rf_best = None
    y_pred_best = None
    for nama, clf in models.items():
        clf.fit(X_latih, y_latih)
        yp_te = clf.predict(X_uji)
        eval_rows.append({
            "Model": nama,
            "Akurasi Uji": accuracy_score(y_uji, yp_te),
            "Precision (Macro)": precision_score(y_uji, yp_te, average="macro", zero_division=0),
            "Recall (Macro)": recall_score(y_uji, yp_te, average="macro", zero_division=0),
            "Macro F1-Score": f1_score(y_uji, yp_te, average="macro", zero_division=0),
            "Weighted F1-Score": f1_score(y_uji, yp_te, average="weighted", zero_division=0),
        })
        if nama == "Random Forest (Model Utama)":
            rf_best = clf
            y_pred_best = yp_te

    eval_df = pd.DataFrame(eval_rows)

    tingkat = {k: i for i, k in enumerate(CLASS_ORDER)}
    aktual_t = np.array([tingkat[nama_kelas[i]] for i in y_uji])
    pred_t = np.array([tingkat[nama_kelas[i]] for i in y_pred_best])
    within_1 = float((np.abs(aktual_t - pred_t) <= 1).mean())

    fi_map = {
        "price_z": "Harga Sewa (price_z)",
        "seats": "Jumlah Kursi (seats)",
        "doors": "Jumlah Pintu (doors)",
        "is_automatic": "Transmisi Otomatis",
        "no_of_ratings": "Jumlah Ulasan Pemasok",
        "location": "Skor Lokasi Pemasok",
        "pickup_time": "Skor Waktu Penjemputan",
        "efficiency": "Skor Efisiensi Pemasok",
        "cleanliness": "Skor Kebersihan",
        "value_for_money": "Skor Value for Money",
    }
    fi_raw = pd.Series(rf_best.feature_importances_, index=X_latih.columns).sort_values(ascending=False).head(8)
    fi_df = pd.DataFrame({
        "Faktor": [fi_map.get(k, k) for k in fi_raw.index],
        "Pengaruh (%)": (fi_raw.values * 100).round(2),
    })

    return {
        "df_raw": df,
        "df_special": df_special,
        "model": rf_best,
        "feature_cols": list(X_latih.columns),
        "classes": nama_kelas,
        "medians": medians.to_dict(),
        "median_no_ratings": int(latih["no_of_ratings"].median()),
        "price_stats": price_stats,
        "g_mean": g_mean,
        "g_std": g_std,
        "eval_df": eval_df,
        "fi_df": fi_df,
        "within_1": within_1,
        "n_train": len(X_latih),
        "n_test": len(X_uji),
    }


def build_feature_row(bundle, inputs):
    row = {col: 0 for col in bundle["feature_cols"]}

    log_p = np.log(max(inputs["price"], 1.0))
    cur = inputs["currency"]
    if cur in bundle["price_stats"].index:
        m = float(bundle["price_stats"].loc[cur, "mean"])
        s = float(bundle["price_stats"].loc[cur, "std"]) or bundle["g_std"]
    else:
        m, s = bundle["g_mean"], bundle["g_std"]
    price_z = (log_p - m) / s

    row["aircon"] = int(inputs["aircon"])
    row["doors"] = int(inputs["doors"])
    row["seats"] = int(inputs["seats"])
    row["is_automatic"] = int(inputs["transmission"] == "Automatic")
    row["mileage_unlimited"] = int(inputs["mileage_unlimited"])
    row["mileage_km"] = 0.0 if inputs["mileage_unlimited"] else float(inputs["mileage_km"])
    row["price_z"] = float(price_z)
    row["rating_missing"] = 0
    row["no_of_ratings"] = int(inputs["no_of_ratings"])

    for rc in RATING_COLS:
        row[rc] = float(inputs["rating_avg"])

    loc_col = f"supplier_loction_type_{inputs['location_type']}"
    if loc_col in row:
        row[loc_col] = 1
    cty_col = f"country_{inputs['country']}"
    if cty_col in row:
        row[cty_col] = 1

    return pd.DataFrame([row], columns=bundle["feature_cols"]), price_z


def label_harga(pz):
    if pz < -0.7:
        return "Sangat Ekonomis"
    if pz < -0.2:
        return "Di Bawah Rata-rata"
    if pz <= 0.4:
        return "Rata-rata Pasar"
    if pz <= 1.0:
        return "Di Atas Rata-rata"
    return "Segmen Premium / Mewah"


def kpi_html(label, value, note=""):
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-note">{note}</div>
    </div>
    """


# ======================== HEADER HERO ========================
bundle = load_and_train()

st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-tag">FINAL PROJECT UAS • MACHINE LEARNING • POLITEKNIK CALTEX RIAU</div>
        <div class="hero-title">🚗 Prediksi Kategori Mobil Rental</div>
        <div class="hero-sub">
            Klasifikasi kelompok kendaraan favorit penyewa (<i>Mini</i> hingga <i>Luxury</i>) menggunakan algoritma
            <b>Random Forest</b> dengan pipeline anti-<i>data leakage</i> dan validasi <i>StratifiedGroupKFold</i>.
        </div>
        <div class="hero-meta">
            <span class="hero-pill">👤 Muhammad Salman Arrifqi (2455301126)</span>
            <span class="hero-pill">🏫 3 TI E — Teknik Informatika</span>
            <span class="hero-pill">🌲 Random Forest (300 Pohon)</span>
            <span class="hero-pill">📦 {bundle['n_train']} Latih / {bundle['n_test']} Uji • 33 Fitur</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "🔮 Cek Kategori Mobil",
    "📊 Performa Model",
    "📁 Eksplorasi Dataset",
])

# ======================== TAB 1: CEK KATEGORI MOBIL ========================
with tab1:
    st.markdown('<div class="sec-title">1. Pilih Contoh Mobil Cepat (Opsional)</div>', unsafe_allow_html=True)

    presets = {
        "🚙 Mobil Kota Murah (Mini)": dict(
            price=45.0, currency="EUR", seats=4, doors=2,
            transmission="Manual", country="ES"
        ),
        "🚗 Mobil Harian (Compact)": dict(
            price=155.0, currency="EUR", seats=5, doors=4,
            transmission="Manual", country="PT"
        ),
        "🚘 Mobil Premium (Premium)": dict(
            price=315.0, currency="EUR", seats=5, doors=4,
            transmission="Automatic", country="IT"
        ),
        "✨ Mobil Mewah (Luxury)": dict(
            price=430.0, currency="EUR", seats=5, doors=4,
            transmission="Automatic", country="DE"
        ),
    }

    if "preset" not in st.session_state:
        st.session_state["preset"] = presets["🚗 Mobil Harian (Compact)"]

    cols_btn = st.columns(4)
    for idx, (lbl, val) in enumerate(presets.items()):
        if cols_btn[idx].button(lbl, use_container_width=True):
            st.session_state["preset"] = val

    p = st.session_state["preset"]
    st.write("")

    col_form, col_result = st.columns([1.15, 1], gap="large")

    with col_form:
        st.markdown('<div class="sec-title">2. Atur Harga & Spesifikasi Mobil</div>', unsafe_allow_html=True)
        with st.form("form_prediksi"):
            f1, f2 = st.columns(2)
            with f1:
                price = st.number_input(
                    "Harga Sewa (untuk 2 Hari)",
                    min_value=10.0, max_value=60000.0,
                    value=float(p["price"]), step=5.0,
                    help="Masukkan total harga penawaran sewa selama 2 hari."
                )
                seats = st.selectbox(
                    "Jumlah Kursi", [2, 4, 5, 7, 9],
                    index=[2, 4, 5, 7, 9].index(p["seats"])
                )
                transmission = st.radio(
                    "Jenis Transmisi", ["Manual", "Automatic"],
                    index=0 if p["transmission"] == "Manual" else 1,
                    horizontal=True
                )

            with f2:
                currency = st.selectbox(
                    "Mata Uang", ["EUR", "GBP", "CHF", "DKK", "TRY"],
                    index=["EUR", "GBP", "CHF", "DKK", "TRY"].index(p["currency"])
                )
                doors = st.selectbox(
                    "Jumlah Pintu", [2, 3, 4, 5],
                    index=[2, 3, 4, 5].index(p["doors"])
                )
                country_keys = list(COUNTRY_LABELS.keys())
                country = st.selectbox(
                    "Negara Bandara",
                    country_keys,
                    index=country_keys.index(p["country"]),
                    format_func=lambda k: COUNTRY_LABELS[k]
                )

            with st.expander("⚙️ Pengaturan Tambahan (Opsional — nilai rata-rata sudah terisi)"):
                e1, e2 = st.columns(2)
                with e1:
                    aircon = st.checkbox("Dilengkapi AC", value=True)
                    mileage_unlimited = st.checkbox("Jarak Tempuh Unlimited", value=True)
                    mileage_km = st.number_input(
                        "Batas Jarak (km)", min_value=0, max_value=5000,
                        value=0, step=50, disabled=mileage_unlimited
                    )
                with e2:
                    location_type = st.selectbox(
                        "Lokasi Pengambilan",
                        ["In Terminal", "Car Rental Centre", "Shuttle Bus", "Meet & Greet", "Downtown"],
                        index=0
                    )
                    rating_avg = st.slider("Rata-rata Rating Pemasok (0–10)", 0.0, 10.0, 8.0, 0.1)
                    no_of_ratings = st.number_input(
                        "Jumlah Ulasan Pemasok", min_value=0, max_value=50000,
                        value=bundle["median_no_ratings"], step=50
                    )

            st.form_submit_button(
                "🔮 Prediksi Kategori Sekarang", type="primary", use_container_width=True
            )

    with col_result:
        st.markdown('<div class="sec-title">Hasil Klasifikasi Model</div>', unsafe_allow_html=True)
        inputs = {
            "price": price,
            "currency": currency,
            "seats": seats,
            "doors": doors,
            "transmission": transmission,
            "country": country,
            "aircon": aircon,
            "mileage_unlimited": mileage_unlimited,
            "mileage_km": mileage_km,
            "location_type": location_type,
            "rating_avg": rating_avg,
            "no_of_ratings": no_of_ratings,
        }
        X_in, pz = build_feature_row(bundle, inputs)
        proba = bundle["model"].predict_proba(X_in)[0]
        order_idx = np.argsort(proba)[::-1]
        top_class = bundle["classes"][order_idx[0]]
        top_conf = float(proba[order_idx[0]])

        bg, bdr, b_bg, b_txt, tier_lbl, desc = CLASS_STYLE[top_class]

        st.markdown(
            f"""
            <div class="result-card" style="background:{bg}; border:1.5px solid {bdr};">
                <span class="result-badge" style="background:{b_bg}; color:{b_txt};">{tier_lbl}</span>
                <div class="result-class">{top_class}</div>
                <p class="result-desc">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2 = st.columns(2)
        m1.markdown(
            kpi_html("Keyakinan Model", f"{top_conf:.1%}", "Probabilitas kelas teratas"),
            unsafe_allow_html=True,
        )
        m2.markdown(
            kpi_html("Posisi Harga", label_harga(pz), f"Skor price_z: {pz:+.2f}"),
            unsafe_allow_html=True,
        )

        st.write("")
        st.markdown("**3 Kemungkinan Kategori Teratas:**")
        for rank in range(3):
            cls_name = bundle["classes"][order_idx[rank]]
            cls_prob = float(proba[order_idx[rank]])
            st.markdown(f"**{rank + 1}. {cls_name}** — `{cls_prob:.1%}`")
            st.progress(min(max(cls_prob, 0.0), 1.0))

        with st.expander("📊 Lihat grafik probabilitas seluruh 8 kategori"):
            proba_df = pd.DataFrame({
                "Kategori": bundle["classes"],
                "Probabilitas (%)": (proba * 100).round(1),
            })
            chart_p = (
                alt.Chart(proba_df)
                .mark_bar(cornerRadiusEnd=6, color="#0F3557")
                .encode(
                    x=alt.X("Probabilitas (%):Q", scale=alt.Scale(domain=[0, 100]), title="Probabilitas (%)"),
                    y=alt.Y("Kategori:N", sort="-x", title=""),
                    tooltip=["Kategori", "Probabilitas (%)"],
                )
                .properties(height=240)
            )
            st.altair_chart(chart_p, use_container_width=True)

# ======================== TAB 2: PERFORMA MODEL ========================
with tab2:
    st.markdown('<div class="sec-title">Ringkasan Kinerja Model Utama (Random Forest)</div>', unsafe_allow_html=True)
    rf_row = bundle["eval_df"].loc[bundle["eval_df"]["Model"] == "Random Forest (Model Utama)"].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi_html("Akurasi Uji", f"{rf_row['Akurasi Uji']:.2%}", "Data uji 604 baris (Group Split)"), unsafe_allow_html=True)
    k2.markdown(kpi_html("Macro F1-Score", f"{rf_row['Macro F1-Score']:.4f}", "Metrik utama kelas tidak seimbang"), unsafe_allow_html=True)
    k3.markdown(kpi_html("Weighted F1-Score", f"{rf_row['Weighted F1-Score']:.4f}", "Rata-rata tertimbang per kelas"), unsafe_allow_html=True)
    k4.markdown(kpi_html("Tepat / Meleset ≤ 1", f"{bundle['within_1']:.2%}", "Prediksi tepat atau tetangga langsung"), unsafe_allow_html=True)

    st.write("")
    st.info(
        "💡 **Cara Membaca Hasil:** Evaluasi dilakukan pada **604 data uji** yang pasangan pemasok–bandaranya "
        "**0% tumpang tindih** dengan data latih (anti-*data leakage*). Random Forest unggul atas seluruh model "
        "pembanding, dan lebih dari **85%** prediksinya tepat atau hanya bergeser 1 tingkat bertetangga."
    )

    c_left, c_right = st.columns([1.1, 1], gap="large")
    with c_left:
        st.markdown('<div class="sec-title">Perbandingan 4 Algoritma</div>', unsafe_allow_html=True)
        chart_m = (
            alt.Chart(bundle["eval_df"])
            .mark_bar(cornerRadiusEnd=6)
            .encode(
                x=alt.X("Macro F1-Score:Q", scale=alt.Scale(domain=[0, 0.6]), title="Macro F1-Score"),
                y=alt.Y("Model:N", sort="-x", title=""),
                color=alt.condition(
                    alt.datum.Model == "Random Forest (Model Utama)",
                    alt.value("#0F3557"),
                    alt.value("#94A3B8"),
                ),
                tooltip=["Model", alt.Tooltip("Akurasi Uji:Q", format=".2%"), alt.Tooltip("Macro F1-Score:Q", format=".4f")],
            )
            .properties(height=210)
        )
        st.altair_chart(chart_m, use_container_width=True)

        st.dataframe(
            bundle["eval_df"].style.format({
                "Akurasi Uji": "{:.2%}",
                "Precision (Macro)": "{:.4f}",
                "Recall (Macro)": "{:.4f}",
                "Macro F1-Score": "{:.4f}",
                "Weighted F1-Score": "{:.4f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

    with c_right:
        st.markdown('<div class="sec-title">Faktor Paling Menentukan (Feature Importance)</div>', unsafe_allow_html=True)
        chart_fi = (
            alt.Chart(bundle["fi_df"])
            .mark_bar(cornerRadiusEnd=6, color="#1E5A8A")
            .encode(
                x=alt.X("Pengaruh (%):Q", title="Tingkat Kepentingan (%)"),
                y=alt.Y("Faktor:N", sort="-x", title=""),
                tooltip=["Faktor", "Pengaruh (%)"],
            )
            .properties(height=310)
        )
        st.altair_chart(chart_fi, use_container_width=True)
        st.caption(
            "Harga sewa ternormalisasi (`price_z`) paling dominan (~47%), diikuti spesifikasi fisik "
            "(`seats`, `doors`, `is_automatic`). Skor layanan pemasok berpengaruh jauh lebih kecil."
        )

# ======================== TAB 3: EKSPLORASI DATASET ========================
with tab3:
    st.markdown('<div class="sec-title">Ringkasan Car Rental Dataset (Kaggle)</div>', unsafe_allow_html=True)
    df_raw = bundle["df_raw"]

    d1, d2, d3, d4 = st.columns(4)
    d1.markdown(kpi_html("Total Penawaran", f"{len(df_raw):,}", "0 nilai kosong & 0 duplikat"), unsafe_allow_html=True)
    d2.markdown(kpi_html("Kolom Awal / Fitur", f"{df_raw.shape[1]} → {len(bundle['feature_cols'])}", "Hasil cleaning & encoding"), unsafe_allow_html=True)
    d3.markdown(kpi_html("Cakupan Lokasi", "14 Bandara", "13 kota di 11 negara Eropa"), unsafe_allow_html=True)
    d4.markdown(kpi_html("Mata Uang", f"{df_raw['currency'].nunique()} Mata Uang", "EUR, TRY, GBP, CHF, DKK"), unsafe_allow_html=True)

    st.write("")
    g1, g2 = st.columns([1.25, 1], gap="large")
    dist_df = df_raw["group"].value_counts().rename_axis("Kategori").reset_index(name="Jumlah")
    dist_df["Persentase (%)"] = (dist_df["Jumlah"] / len(df_raw) * 100).round(2)

    with g1:
        st.markdown('<div class="sec-title">Sebaran 9 Kategori Kendaraan</div>', unsafe_allow_html=True)
        chart_dist = (
            alt.Chart(dist_df)
            .mark_bar(cornerRadiusEnd=6, color="#0F3557")
            .encode(
                x=alt.X("Jumlah:Q", title="Jumlah Penawaran"),
                y=alt.Y("Kategori:N", sort="-x", title=""),
                tooltip=["Kategori", "Jumlah", "Persentase (%)"],
            )
            .properties(height=300)
        )
        st.altair_chart(chart_dist, use_container_width=True)

    with g2:
        st.markdown('<div class="sec-title">Tabel Distribusi Target</div>', unsafe_allow_html=True)
        st.dataframe(dist_df, use_container_width=True, hide_index=True)

    st.warning(
        f"**Catatan Khusus Kelas Special ({len(bundle['df_special'])} data / 0,44%):** "
        "Disisihkan dari pemodelan utama karena sampelnya terlalu kecil untuk dibagi ke data latih dan uji. "
        "Seluruh unit Special bertransmisi Automatic dengan median harga EUR tertinggi (~682 EUR)."
    )

    with st.expander("🔍 Lihat 15 Contoh Data Mentah"):
        sample_cols = ["country", "city", "product_name", "group", "transmission", "seats", "doors", "price", "currency"]
        st.dataframe(df_raw[sample_cols].head(15), use_container_width=True, hide_index=True)

# ======================== FOOTER ========================
st.markdown(
    """
    <div class="app-footer">
        Proyek Akhir Machine Learning • Muhammad Salman Arrifqi (2455301126 — 3 TI E) •
        Dosen Pengampu: Assad Hidayat, S.Kom., M.Kom. • Politeknik Caltex Riau
    </div>
    """,
    unsafe_allow_html=True,
)
