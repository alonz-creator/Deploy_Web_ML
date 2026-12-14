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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(
    page_title="Klasifikasi Kelompok Kendaraan Rental — Random Forest",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

RATING_COLS = [
    "average", "cleanliness", "condition", "dropoff_time",
    "efficiency", "location", "pickup_time", "value_for_money"
]

COUNTRY_LABELS = {
    "CH": "CH — Swiss",
    "DE": "DE — Jerman",
    "DK": "DK — Denmark",
    "ES": "ES — Spanyol",
    "FR": "FR — Prancis",
    "GB": "GB — Inggris",
    "IE": "IE — Irlandia",
    "IT": "IT — Italia",
    "NL": "NL — Belanda",
    "PT": "PT — Portugal",
    "TR": "TR — Turki",
}

CLASS_ORDER = [
    "Mini", "Economy", "Compact", "Intermediate",
    "Standard", "Full-size", "Premium", "Luxury"
]

CLASS_DESC = {
    "Mini": "Mobil kota berukuran sangat kecil (umumnya 4 kursi, 2–4 pintu, manual, tarif paling ekonomis).",
    "Economy": "Mobil hemat bahan bakar berukuran kecil (4–5 kursi, tarif terjangkau).",
    "Compact": "Kelas mayoritas di pasar penawaran (5 kursi, 4–5 pintu, serbaguna untuk perjalanan harian).",
    "Intermediate": "Mobil menengah dengan ruang kabin & bagasi lebih lega dibanding Compact.",
    "Standard": "Mobil standar menengah-atas untuk kenyamanan perjalanan jarak jauh.",
    "Full-size": "Mobil berukuran penuh dengan kabin luas; rentang harga sering beririsan dengan Premium.",
    "Premium": "Mobil kelas premium (didominasi transmisi otomatis dan merek kelas atas).",
    "Luxury": "Mobil mewah kelas atas dengan tarif tertinggi pada pemodelan utama.",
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


@st.cache_resource(show_spinner="Melatih model Random Forest dari dataset...")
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

    # 2. Tangani skor penilaian 0 -> NaN + penanda rating_missing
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

    # 6. Pembagian data 80:20 StratifiedGroupKFold (anti-leakage)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    idx_latih, idx_uji = next(
        sgkf.split(df_main, df_main["group"], groups=df_main["supplier_airport"])
    )
    latih = df_main.iloc[idx_latih].copy()
    uji = df_main.iloc[idx_uji].copy()

    # Imputasi median & normalisasi harga hanya dari data latih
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

    # Latih 4 model pembanding
    models = {
        "Baseline (Kelas Mayoritas)": DummyClassifier(strategy="most_frequent"),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42
        ),
        "Logistic Regression (+Scaler)": Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "Random Forest (Terbaik CV)": RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=1,
            class_weight=None, random_state=42, n_jobs=-1
        ),
    }

    eval_rows = []
    rf_best = None
    y_pred_best = None
    for nama, clf in models.items():
        clf.fit(X_latih, y_latih)
        yp_tr = clf.predict(X_latih)
        yp_te = clf.predict(X_uji)
        eval_rows.append({
            "Model": nama,
            "Train Acc": accuracy_score(y_latih, yp_tr),
            "Test Acc": accuracy_score(y_uji, yp_te),
            "Precision (Macro)": precision_score(y_uji, yp_te, average="macro", zero_division=0),
            "Recall (Macro)": recall_score(y_uji, yp_te, average="macro", zero_division=0),
            "F1 (Macro)": f1_score(y_uji, yp_te, average="macro", zero_division=0),
            "F1 (Weighted)": f1_score(y_uji, yp_te, average="weighted", zero_division=0),
        })
        if nama == "Random Forest (Terbaik CV)":
            rf_best = clf
            y_pred_best = yp_te

    eval_df = pd.DataFrame(eval_rows)

    # Kesalahan berjenjang
    tingkat = {k: i for i, k in enumerate(CLASS_ORDER)}
    aktual_t = np.array([tingkat[nama_kelas[i]] for i in y_uji])
    pred_t = np.array([tingkat[nama_kelas[i]] for i in y_pred_best])
    selisih = np.abs(aktual_t - pred_t)
    within_1 = float((selisih <= 1).mean())

    # Feature importance
    fi_df = (
        pd.Series(rf_best.feature_importances_, index=X_latih.columns)
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )
    fi_df.columns = ["Fitur", "Importance"]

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
    row["rating_missing"] = int(inputs["rating_missing"])
    row["no_of_ratings"] = int(inputs["no_of_ratings"])

    for rc in RATING_COLS:
        if inputs["rating_missing"]:
            row[rc] = float(bundle["medians"][rc])
        else:
            row[rc] = float(inputs["ratings"][rc])

    loc_col = f"supplier_loction_type_{inputs['location_type']}"
    if loc_col in row:
        row[loc_col] = 1
    cty_col = f"country_{inputs['country']}"
    if cty_col in row:
        row[cty_col] = 1

    return pd.DataFrame([row], columns=bundle["feature_cols"]), price_z


# ======================== UI UTAMA ========================
bundle = load_and_train()

with st.sidebar:
    st.markdown("### 🚗 Proyek Akhir Machine Learning")
    st.markdown(
        "**Klasifikasi Kelompok Kendaraan Favorit Penyewa Menggunakan Algoritma Random Forest**"
    )
    st.divider()
    st.markdown(
        """
        **Penyusun:** Muhammad Salman Arrifqi  
        **NIM:** 2455301126  
        **Kelas:** 3 TI E  
        **Prodi:** Teknik Informatika — Politeknik Caltex Riau  
        **Dosen:** Assad Hidayat, S.Kom., M.Kom.
        """
    )
    st.divider()
    st.caption(
        f"Model: Random Forest (300 pohon) | Latih: {bundle['n_train']} baris | "
        f"Uji: {bundle['n_test']} baris | Fitur: {len(bundle['feature_cols'])}"
    )

st.title("🚗 Klasifikasi Kelompok Kendaraan Rental")
st.caption(
    "Aplikasi prediksi berbasis Random Forest (300 pohon) dengan pipeline anti-data leakage "
    "dan validasi StratifiedGroupKFold pada Car Rental Dataset (Kaggle)."
)

tab_pred, tab_eval, tab_eda = st.tabs([
    "🔍 Prediksi Kendaraan",
    "📊 Evaluasi & Performa Model",
    "📁 Eksplorasi Dataset (EDA)",
])

# ======================== TAB 1: PREDIKSI ========================
with tab_pred:
    st.subheader("Simulasi Prediksi Kelompok Kendaraan")
    st.write(
        "Masukkan spesifikasi penawaran kendaraan di bawah ini atau gunakan tombol contoh cepat "
        "untuk melihat hasil klasifikasi beserta distribusi probabilitasnya."
    )

    # Preset contoh cepat
    presets = {
        "Fiat 500 (Mini)": dict(
            price=45.0, currency="EUR", seats=4, doors=2,
            transmission="Manual", aircon=True, mileage_unlimited=True,
            mileage_km=0, country="ES", location_type="In Terminal"
        ),
        "Alfa Romeo Giulietta (Compact)": dict(
            price=155.0, currency="EUR", seats=5, doors=4,
            transmission="Manual", aircon=True, mileage_unlimited=True,
            mileage_km=0, country="PT", location_type="In Terminal"
        ),
        "Tesla Model Y (Premium)": dict(
            price=315.0, currency="EUR", seats=5, doors=4,
            transmission="Automatic", aircon=True, mileage_unlimited=True,
            mileage_km=0, country="IT", location_type="In Terminal"
        ),
        "Audi A6 (Luxury)": dict(
            price=430.0, currency="EUR", seats=5, doors=4,
            transmission="Automatic", aircon=True, mileage_unlimited=True,
            mileage_km=0, country="DE", location_type="In Terminal"
        ),
    }

    if "preset" not in st.session_state:
        st.session_state["preset"] = presets["Alfa Romeo Giulietta (Compact)"]

    p_cols = st.columns(len(presets))
    for i, (label, vals) in enumerate(presets.items()):
        if p_cols[i].button(label, use_container_width=True):
            st.session_state["preset"] = vals

    cur_p = st.session_state["preset"]

    with st.form("form_prediksi"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**1. Harga & Lokasi**")
            currency = st.selectbox(
                "Mata Uang", ["EUR", "GBP", "CHF", "DKK", "TRY"],
                index=["EUR", "GBP", "CHF", "DKK", "TRY"].index(cur_p["currency"])
            )
            price = st.number_input(
                "Harga Sewa (2 Hari)", min_value=10.0, max_value=60000.0,
                value=float(cur_p["price"]), step=5.0
            )
            country_keys = list(COUNTRY_LABELS.keys())
            country = st.selectbox(
                "Negara Bandara", country_keys,
                index=country_keys.index(cur_p["country"]),
                format_func=lambda k: COUNTRY_LABELS[k]
            )
            loc_types = ["In Terminal", "Car Rental Centre", "Shuttle Bus", "Meet & Greet", "Downtown"]
            location_type = st.selectbox(
                "Tipe Lokasi Pemasok", loc_types,
                index=loc_types.index(cur_p["location_type"])
            )

        with c2:
            st.markdown("**2. Spesifikasi Fisik**")
            seats = st.selectbox("Jumlah Kursi (seats)", [2, 4, 5, 7, 9], index=[2, 4, 5, 7, 9].index(cur_p["seats"]))
            doors = st.selectbox("Jumlah Pintu (doors)", [2, 3, 4, 5], index=[2, 3, 4, 5].index(cur_p["doors"]))
            transmission = st.radio(
                "Transmisi", ["Manual", "Automatic"],
                index=0 if cur_p["transmission"] == "Manual" else 1, horizontal=True
            )
            aircon = st.checkbox("Dilengkapi AC (Aircon)", value=cur_p["aircon"])

        with c3:
            st.markdown("**3. Jarak Tempuh & Rating**")
            mileage_unlimited = st.checkbox("Jarak Tempuh Unlimited", value=cur_p["mileage_unlimited"])
            mileage_km = st.number_input(
                "Batas Jarak (km, jika terbatas)", min_value=0, max_value=5000,
                value=int(cur_p["mileage_km"]), step=50, disabled=mileage_unlimited
            )
            rating_missing = st.checkbox("Pemasok Belum Memiliki Penilaian (Rating = 0)", value=False)
            no_of_ratings = st.number_input(
                "Jumlah Ulasan Pemasok", min_value=0, max_value=50000,
                value=bundle["median_no_ratings"], step=50, disabled=rating_missing
            )

        with st.expander("Pengaturan Lanjutan: Skor Penilaian Pemasok (Default = Median Data Latih)"):
            r_cols_ui = st.columns(4)
            ratings_input = {}
            for idx_r, rc in enumerate(RATING_COLS):
                with r_cols_ui[idx_r % 4]:
                    ratings_input[rc] = st.slider(
                        rc, 0.0, 10.0, float(round(bundle["medians"][rc], 1)), 0.1,
                        disabled=rating_missing
                    )

        submitted = st.form_submit_button("🔮 Prediksi Kelompok Kendaraan", type="primary", use_container_width=True)

    if submitted:
        inputs = {
            "price": price,
            "currency": currency,
            "seats": seats,
            "doors": doors,
            "transmission": transmission,
            "aircon": aircon,
            "mileage_unlimited": mileage_unlimited,
            "mileage_km": mileage_km,
            "country": country,
            "location_type": location_type,
            "rating_missing": rating_missing,
            "no_of_ratings": 0 if rating_missing else no_of_ratings,
            "ratings": ratings_input,
        }
        X_in, pz = build_feature_row(bundle, inputs)
        proba = bundle["model"].predict_proba(X_in)[0]
        pred_idx = int(np.argmax(proba))
        pred_class = bundle["classes"][pred_idx]
        conf = float(proba[pred_idx])

        st.divider()
        res1, res2, res3 = st.columns(3)
        res1.metric("Kelompok Kendaraan Diprediksi", pred_class)
        res2.metric("Tingkat Keyakinan (Probabilitas)", f"{conf:.1%}")
        res3.metric("Skor Harga Ternormalisasi (price_z)", f"{pz:+.2f}")

        st.info(f"**Karakteristik {pred_class}:** {CLASS_DESC.get(pred_class, '-')}")

        proba_df = pd.DataFrame({
            "Kelompok": bundle["classes"],
            "Probabilitas": proba,
        }).sort_values("Probabilitas", ascending=False)

        st.markdown("**Distribusi Probabilitas untuk Seluruh 8 Kelas:**")
        st.bar_chart(proba_df.set_index("Kelompok"), height=280)

# ======================== TAB 2: EVALUASI ========================
with tab_eval:
    st.subheader("Ringkasan Performa Model (Group Split 80:20)")
    rf_row = bundle["eval_df"].loc[bundle["eval_df"]["Model"] == "Random Forest (Terbaik CV)"].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy", f"{rf_row['Test Acc']:.2%}")
    m2.metric("Macro F1-Score", f"{rf_row['F1 (Macro)']:.4f}")
    m3.metric("Weighted F1-Score", f"{rf_row['F1 (Weighted)']:.4f}")
    m4.metric("Tepat / Meleset ≤ 1 Tingkat", f"{bundle['within_1']:.2%}")

    st.markdown("#### Perbandingan 4 Algoritma pada Data Uji (n = 604, 0 Pemasok–Bandara Tumpang Tindih)")
    st.dataframe(
        bundle["eval_df"].style.format({
            "Train Acc": "{:.2%}",
            "Test Acc": "{:.2%}",
            "Precision (Macro)": "{:.4f}",
            "Recall (Macro)": "{:.4f}",
            "F1 (Macro)": "{:.4f}",
            "F1 (Weighted)": "{:.4f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### 10 Fitur Paling Berpengaruh (Feature Importance — Random Forest)")
    st.bar_chart(bundle["fi_df"].set_index("Fitur"), height=320)
    st.caption(
        "Catatan: price_z (harga ternormalisasi per mata uang) menjadi pendorong utama klasifikasi, "
        "diikuti spesifikasi fisik (seats, doors, is_automatic). Nilai importance menunjukkan kontribusi prediktif, bukan sebab-akibat."
    )

# ======================== TAB 3: EDA ========================
with tab_eda:
    st.subheader("Ringkasan Car Rental Dataset (Kaggle)")
    df_raw = bundle["df_raw"]
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Jumlah Baris", f"{df_raw.shape[0]:,}")
    e2.metric("Jumlah Kolom", df_raw.shape[1])
    e3.metric("Nilai Kosong / Duplikat", "0 / 0")
    e4.metric("Mata Uang", df_raw["currency"].nunique())

    st.markdown("#### Distribusi 9 Kelas Target (`group`)")
    dist_df = df_raw["group"].value_counts().rename_axis("Kelompok").to_frame("Jumlah Penawaran")
    dist_df["Persentase (%)"] = (dist_df["Jumlah Penawaran"] / len(df_raw) * 100).round(2)
    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        st.bar_chart(dist_df["Jumlah Penawaran"], height=300)
    with c_right:
        st.dataframe(dist_df, use_container_width=True)

    st.markdown("#### Contoh Data Penawaran")
    sample_cols = ["country", "city", "product_name", "group", "transmission", "seats", "doors", "price", "currency"]
    st.dataframe(df_raw[sample_cols].head(15), use_container_width=True, hide_index=True)

    st.warning(
        f"**Catatan Kelas Special ({len(bundle['df_special'])} baris / 0,44%):** "
        "Disisihkan dari pemodelan utama karena jumlah sampel terlalu kecil untuk dibagi ke data latih dan uji. "
        "Seluruh unit Special bertransmisi Automatic dengan median harga EUR tertinggi (~682 EUR)."
    )
