# StrokeLens • Research Dashboard

Dashboard Streamlit untuk penelitian **Evaluating Stroke Classification Performance through Different
Class-Imbalance Handling Strategies** (5 classifier: LR, DT, RF, KNN, XGB; 6 strategi: Baseline,
ClassWeight, RandomOS, SMOTE, Borderline-SMOTE, ADASYN; 29 kombinasi).

## 1. Buat artefak (wajib sekali, di Google Colab)

Repo ini belum berisi model maupun data. Di Colab, unggah `strokelens.zip`, lalu:

```python
!unzip -q strokelens.zip
%cd strokelens
!pip install -q scikit-posthocs
!python export_artifacts.py
```

Dataset diunduh lewat `kagglehub` seperti di notebook. Bila sudah punya CSV:
`python export_artifacts.py --csv healthcare-dataset-stroke-data.csv`.

Lihat baris `Verifikasi vs notebook: ... berbeda` di akhir log. Lalu unduh hasilnya:

```python
from google.colab import files
files.download('/content/strokelens_ready.zip')
```

Skrip juga menulis ulang `requirements.txt` dengan versi library yang sama dengan saat model disimpan,
dan mencetak versi Python yang harus dipilih saat deploy.

## 2. Jalankan lokal (opsional)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 3. Push ke GitHub

Ekstrak `strokelens_ready.zip`, lalu dari dalam folder `strokelens`:

```bash
git init
git add .
git commit -m "StrokeLens dashboard"
git branch -M main
git remote add origin https://github.com/USERNAME/strokelens.git
git push -u origin main
```

Lewat situs GitHub (*Add file → Upload files*), pastikan folder `.streamlit`, `artifacts`, `data`,
`utils`, dan `views` ikut terunggah. Folder berawalan titik tersembunyi di sebagian file manager.

## 4. Deploy di Streamlit Community Cloud

1. Buka https://share.streamlit.io dan masuk dengan GitHub.
2. *Create app* → pilih repo, branch `main`, main file `app.py`.
3. *Advanced settings* → pilih versi Python sesuai pesan skrip export.
4. *Deploy*.

## Struktur

```
strokelens/
├── app.py                  # navigasi sidebar dan routing
├── export_artifacts.py     # replika pipeline notebook -> artefak
├── requirements.txt
├── .streamlit/config.toml
├── views/                  # 5 halaman
├── utils/                  # data, preprocessing, SHAP, grafik, CSS, ilustrasi
├── tools/                  # pembaca output notebook
├── reference/              # angka dari output notebook (untuk verifikasi)
├── artifacts/              # dihasilkan export
└── data/                   # dihasilkan export
```

Folder halaman sengaja bernama `views/`, karena `pages/` akan dibaca Streamlit sebagai multipage otomatis.

## Catatan metodologi

- Model terpilih: Random Forest + ClassWeight, sesuai `model_terbaik = "RF"` di notebook. Alasan yang
  didukung angka: F2 dan MCC CV tertinggi. Notebook juga menyebut "rata-rata peringkat PR-AUC, F2, MCC";
  dengan kriteria itu Decision Tree berada di urutan pertama, jadi narasinya perlu diselaraskan.
- Median imputasi BMI dihitung dari seluruh training set sebelum CV (sama dengan notebook).
- SHAP dihitung dashboard (Shapley eksak, latar 100 sampel training); tidak ada di notebook.
- Perbandingan feature selection tidak ada di notebook, sehingga tidak ditampilkan angkanya.
- Model Score tidak dikalibrasi dan bukan persentase risiko klinis.
- `data/clean_data.csv` berasal dari dataset publik Kaggle *fedesoriano/stroke-prediction-dataset*
  (kolom `id` tidak disertakan). Periksa ketentuan pemakaian di halaman dataset sebelum membuat repo publik.
