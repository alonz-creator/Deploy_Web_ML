import re
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

st.set_page_config(
    page_title="Prediksi Kategori Mobil Rental",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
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

CLASS_INFO = {
    "Mini": ("🟢", "Mobil paling kecil & hemat (biasanya 4 kursi, 2–4 pintu, manual, harga termurah)."),
    "Economy": ("🟢", "Mobil kecil irit bahan bakar dengan harga sewa terjangkau."),
    "Compact": ("🔵", "Kategori paling banyak ditawarkan di pasar (5 kursi, 4–5 pintu, cocok untuk harian)."),
    "Intermediate": ("🔵", "Mobil ukuran sedang dengan kabin dan bagasi lebih lega dari Compact."),
    "Standard": ("🟣", "Mobil menengah-atas untuk perjalanan jarak jauh yang lebih nyaman."),
    "Full-size": ("🟣", "Mobil berukuran penuh dengan ruang luas; harganya sering beririsan dengan Premium."),
    "Premium": ("🟠", "Mobil kelas atas, mayoritas bertransmisi otomatis dari merek premium."),
    "Luxury": ("🟡", "Mobil mewah dengan tarif sewa tertinggi pada pemodelan utama."),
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


@st.cache_resource(show_spinner="Menyiapkan model Random Forest...")
def load_and_train():
    df = pd.read_csv("car rental sample.csv")
    df_clean = df.copy()

    kolom_konstan = [c for c in df_clean.columns if df_clean[c].nunique(dropna=True) <= 1]
    kolom_buang = [
        "product_id", "tid", "supplier_address", "setup_prams",
        "deposit_price", "drive_away_price", "airport_iata", "city", "average_text"
    ]
    kolom_buang = [c for c in kolom_buang if c in df_clean.columns and c not in kolom_konstan]
    df_clean = df_clean.drop(columns=kolom_konstan + kolom_buang)

    mask_nol = (df_clean[RATING_COLS] == 0).all(axis=1)
    df_clean["rating_missing"] = mask_nol.astype(int)
    df_clean.loc[mask_nol, RATING_COLS] = np.nan

    for kol in ["doors", "seats"]:
        df_clean[kol] = df_clean[kol].apply(angka_terbesar).astype(int)
    for kol in df_clean.select_dtypes("object").columns:
        df_clean[kol] = df_clean[kol].str.strip()

    hasil_m = df_clean["mileage"].apply(parse_mileage)
    df_fe = df_clean.copy()
    df_fe["mileage_unlimited"] = [h[0] for h in hasil_m]
    df_fe["mileage_km"] = [h[1] for h in hasil_m]
    df_fe["is_automatic"] = (df_fe["transmission"].str.lower() == "automatic").astype(int)
    df_fe["aircon"] = df_fe["aircon"].astype(int)
    df_fe["log_price"] = np.log(df_fe["price"])
    df_fe["supplier_airport"] = df_fe["supplier_name"] + " | " + df_fe["airport"]

    df_special = df_fe[df_fe["group"] == "Special"].copy()
    df_main = df_fe[df_fe["group"] != "Special"].reset_index(drop=True)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    idx_latih, idx_uji = next(
        sgkf.split(df_main, df_main["group"], groups=df_main["supplier_airport"])
    )
    latih = df_main.iloc[idx_latih].copy()
    uji = df_main.iloc[idx_uji].copy()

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
        "Baseline (Tebak Kelas Terbanyak)": DummyClassifier(strategy="most_frequent"),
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
        "price_z": "Harga Sewa (Ternormalisasi)",
        "seats": "Jumlah Kursi",
        "doors": "Jumlah Pintu",
        "is_automatic": "Transmisi Otomatis",
        "no_of_ratings": "Jumlah Ulasan Pemasok",
        "location": "Skor Lokasi Pemasok",
        "pickup_time": "Skor Waktu Penjemputan",
        "efficiency": "Skor Efisiensi Pemasok",
        "cleanliness": "Skor Kebersihan Mobil",
        "value_for_money": "Skor Value for Money",
    }
    fi_raw = pd.Series(rf_best.feature_importances_, index=X_latih.columns).sort_values(ascending=False).head(8)
    fi_df = pd.DataFrame({
        "Faktor Penentu": [fi_map.get(k, k) for k in fi_raw.index],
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
        return "Jauh lebih murah dari rata-rata"
    if pz < -0.2:
        return "Sedikit lebih murah dari rata-rata"
    if pz <= 0.4:
        return "Sekitar harga rata-rata pasar"
    if pz <= 1.0:
        return "Lebih mahal dari rata-rata"
    return "Jauh lebih mahal (segmen atas)"


# ======================== HALAMAN UTAMA ========================
bundle = load_and_train()

st.title("🚗 Prediksi Kategori Mobil Rental")
st.write(
    "Aplikasi ini membantu menebak **kelompok kendaraan** (*Mini, Economy, Compact, Intermediate, "
    "Standard, Full-size, Premium, atau Luxury*) berdasarkan harga sewa dan spesifikasi mobil "
    "menggunakan algoritma **Random Forest**."
)

tab1, tab2, tab3 = st.tabs([
    "🔮 Cek Kategori Mobil",
    "📊 Performa Model",
    "📖 Tentang Proyek & Data",
])

# ======================== TAB 1: PREDIKSI SEDERHANA ========================
with tab1:
    st.markdown("#### 1. Coba Cepat dengan Contoh Mobil (Opsional)")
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

    st.markdown("#### 2. Atur Harga & Spesifikasi Mobil")
    col_form, col_result = st.columns([1.15, 1], gap="large")

    with col_form:
        with st.form("form_simple"):
            f1, f2 = st.columns(2)
            with f1:
                price = st.number_input(
                    "Harga Sewa (untuk 2 Hari)",
                    min_value=10.0, max_value=60000.0,
                    value=float(p["price"]), step=5.0,
                    help="Harga total penawaran sewa selama 2 hari."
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

            with st.expander("⚙️ Pengaturan Tambahan (Opsional — sudah diisi nilai rata-rata)"):
                e1, e2 = st.columns(2)
                with e1:
                    aircon = st.checkbox("Ada AC", value=True)
                    mileage_unlimited = st.checkbox("Jarak Tempuh Tanpa Batas (Unlimited)", value=True)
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

            submitted = st.form_submit_button(
                "🔮 Prediksi Kategori Mobil", type="primary", use_container_width=True
            )

    with col_result:
        st.markdown("#### Hasil Prediksi")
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
        badge, desc = CLASS_INFO.get(top_class, ("🚗", ""))

        st.success(f"### {badge} Kategori: **{top_class}**")
        st.write(desc)

        m1, m2 = st.columns(2)
        m1.metric("Tingkat Keyakinan Model", f"{top_conf:.1%}")
        m2.metric("Posisi Harga di Pasar", label_harga(pz))

        st.markdown("**3 Kemungkinan Teratas:**")
        for rank in range(3):
            cls_name = bundle["classes"][order_idx[rank]]
            cls_prob = float(proba[order_idx[rank]])
            st.write(f"{rank + 1}. **{cls_name}** — {cls_prob:.1%}")
            st.progress(min(max(cls_prob, 0.0), 1.0))

        with st.expander("Lihat grafik probabilitas semua 8 kategori"):
            proba_df = pd.DataFrame({
                "Kategori": bundle["classes"],
                "Probabilitas (%)": (proba * 100).round(1),
            }).sort_values("Probabilitas (%)", ascending=False)
            st.bar_chart(proba_df.set_index("Kategori"), height=240)

# ======================== TAB 2: PERFORMA MODEL ========================
with tab2:
    st.subheader("Seberapa Baik Model Random Forest Ini?")
    rf_row = bundle["eval_df"].loc[bundle["eval_df"]["Model"] == "Random Forest (Model Utama)"].iloc[0]

    k1, k2, k3 = st.columns(3)
    k1.metric("Akurasi pada Data Uji", f"{rf_row['Akurasi Uji']:.1%}")
    k2.metric("Macro F1-Score", f"{rf_row['Macro F1-Score']:.4f}")
    k3.metric("Tepat atau Meleset 1 Tingkat", f"{bundle['within_1']:.1%}")

    st.info(
        "💡 **Cara Membaca Angka Ini:** Dari 604 data uji (yang pemasok & bandaranya belum pernah dilihat "
        "model saat latihan), Random Forest menebak tepat lebih dari separuh data dan **~86% prediksinya "
        "tepat atau hanya meleset 1 tingkat bertetangga** (misalnya Intermediate terbaca Compact)."
    )

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.markdown("#### Perbandingan 4 Model")
        st.dataframe(
            bundle["eval_df"].style.format({
                "Akurasi Uji": "{:.2%}",
                "Macro F1-Score": "{:.4f}",
                "Weighted F1-Score": "{:.4f}",
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("Random Forest unggul jauh dibandingkan Baseline, Decision Tree, dan Logistic Regression.")

    with c_right:
        st.markdown("#### Faktor yang Paling Menentukan Kategori")
        st.bar_chart(bundle["fi_df"].set_index("Faktor Penentu"), height=280)
        st.caption("Harga sewa (ternormalisasi per mata uang) menjadi penentu terbesar, diikuti kursi, pintu, dan transmisi.")

# ======================== TAB 3: TENTANG PROYEK & DATA ========================
with tab3:
    st.subheader("Tentang Proyek & Dataset")
    st.markdown(
        """
        - **Judul:** Klasifikasi Kelompok Kendaraan Favorit Penyewa Menggunakan Algoritma Random Forest  
        - **Penyusun:** Muhammad Salman Arrifqi (NIM: 2455301126 — Kelas 3 TI E)  
        - **Program Studi:** Teknik Informatika, Politeknik Caltex Riau  
        - **Dosen Pengampu:** Assad Hidayat, S.Kom., M.Kom.
        """
    )

    st.divider()
    df_raw = bundle["df_raw"]
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total Data", f"{len(df_raw):,} penawaran")
    d2.metric("Jumlah Kolom Awal", f"{df_raw.shape[1]} kolom")
    d3.metric("Data Latih / Uji", f"{bundle['n_train']} / {bundle['n_test']}")
    d4.metric("Cakupan", "14 Bandara, 11 Negara")

    st.markdown("#### Sebaran Kategori Mobil pada Dataset")
    dist_df = df_raw["group"].value_counts().rename_axis("Kategori").to_frame("Jumlah")
    dist_df["Persentase (%)"] = (dist_df["Jumlah"] / len(df_raw) * 100).round(2)
    g1, g2 = st.columns([1.2, 1])
    with g1:
        st.bar_chart(dist_df["Jumlah"], height=260)
    with g2:
        st.dataframe(dist_df, use_container_width=True)

    st.warning(
        f"**Catatan Kategori Special ({len(bundle['df_special'])} data / 0,44%):** "
        "Jumlah datanya terlalu sedikit sehingga disisihkan dari pemodelan utama dan dilaporkan terpisah."
    )
