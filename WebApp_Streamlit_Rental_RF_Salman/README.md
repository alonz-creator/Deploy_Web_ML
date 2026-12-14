# Web App Klasifikasi Kelompok Kendaraan Rental (Random Forest)

Aplikasi web interaktif berbasis **Streamlit** untuk proyek akhir UAS Pembelajaran Mesin (Machine Learning):
**Klasifikasi Kelompok Kendaraan Favorit Penyewa Menggunakan Algoritma Random Forest**.

- **Nama:** Muhammad Salman Arrifqi
- **NIM:** 2455301126
- **Kelas:** 3 TI E — Teknik Informatika, Politeknik Caltex Riau

## Isi Paket
- `app.py` — Aplikasi web Streamlit (melatih otomatis model Random Forest 300 pohon dari dataset dengan `@st.cache_resource` sehingga aman dari perbedaan versi library).
- `car rental sample.csv` — Dataset acuan proposal (2.730 baris × 40 kolom).
- `requirements.txt` — Daftar pustaka Python untuk deploy.

## Cara Menjalankan di Laptop (Lokal)
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Cara Deploy Gratis ke Streamlit Community Cloud (Untuk Link UAS)
1. Buat repository baru di **GitHub** (atur ke **Public**).
2. Unggah keempat file di dalam folder ini (`app.py`, `car rental sample.csv`, `requirements.txt`, `README.md`) ke repository tersebut.
3. Buka [share.streamlit.io](https://share.streamlit.io), login dengan akun GitHub, lalu klik **Create app** -> **Yup, I have an app**.
4. Pilih repository kamu, pastikan **Main file path** diisi `app.py`, lalu klik **Deploy!**.
5. Tunggu 1–2 menit hingga aplikasi online, lalu salin link URL-nya untuk dikumpulkan di Google Classroom.
