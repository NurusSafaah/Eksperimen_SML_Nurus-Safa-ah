# Eksperimen SML: Preprocessing Data Telco Customer Churn

Tahap awal dari proyek prediksi *customer churn* pada data pelanggan Telco: eksplorasi data (EDA), pembersihan, dan encoding, yang kemudian **diotomatisasi** menjadi skrip Python dan **GitHub Actions**. Data bersih hasil tahap ini dipakai untuk melatih model di repository [Workflow-CI](https://github.com/NurusSafaah/Workflow-CI).

## Gambaran Dataset

| Item | Nilai |
|---|---|
| Dataset | Telco Customer Churn |
| Jumlah data | 7.043 pelanggan |
| Kolom mentah | 21 (termasuk `customerID` dan target `Churn`) |
| Kolom setelah preprocessing | 20 (`customerID` dibuang) |
| Target | `Churn`: `Yes` (berhenti berlangganan) = 1, `No` = 0 |
| Distribusi target | 5.174 bertahan (73,5%) dan 1.869 churn (26,5%) |

Fitur mencakup profil pelanggan (`gender`, `SeniorCitizen`, `Partner`, `Dependents`), layanan yang dipakai (`PhoneService`, `InternetService`, `OnlineSecurity`, `TechSupport`, `StreamingTV`, dan lainnya), kontrak dan pembayaran (`Contract`, `PaperlessBilling`, `PaymentMethod`), serta numerik `tenure`, `MonthlyCharges`, `TotalCharges`.

## Tahapan

### 1. Eksplorasi Data (notebook)
Dikerjakan di `preprocessing/Eksperimen_Nurus_Safa'ah.ipynb`:
- Proporsi target dengan pie chart (data tidak seimbang, sekitar 26,5% churn).
- Distribusi `tenure`, `MonthlyCharges`, `TotalCharges` dengan histogram.
- Hubungan fitur numerik dengan churn dengan boxplot.
- Churn berdasarkan `Contract`, `InternetService`, `PaymentMethod`, `TechSupport`, `SeniorCitizen` dengan countplot.
- Korelasi fitur numerik dengan target dengan heatmap.

### 2. Preprocessing
| Langkah | Detail |
|---|---|
| Hapus duplikat | Diperiksa. Pada data ini tidak ada baris duplikat |
| Nilai kosong `TotalCharges` | Kolom ini bertipe teks karena ada isian spasi. Dikonversi ke angka, lalu 11 nilai kosong diisi `0` |
| Hapus kolom identitas | `customerID` dibuang karena tidak berguna untuk prediksi |
| Encoding kategori | `LabelEncoder` pada seluruh kolom bertipe teks, termasuk target `Churn` |
| Validasi kualitas | Skrip memeriksa bahwa tidak ada nilai kosong tersisa |

Di notebook, data juga dibagi 80:20 dan diuji coba `StandardScaler` untuk keperluan modelling. File CSV yang disimpan **belum diskalakan**, jadi penskalaan (jika dibutuhkan) dilakukan pada tahap modelling.

### 3. Otomatisasi
- **`preprocessing/automate_nurus_safaah.py`** menjalankan seluruh langkah di atas (muat data, bersihkan, encoding, validasi, simpan) tanpa notebook.
- **GitHub Actions** (`.github/workflows/main.yml`) menjalankan skrip tersebut setiap ada `push` ke `main` (atau manual lewat tombol *Run workflow*), lalu melakukan commit otomatis jika `telco-churn_preprocessing.csv` berubah.

## Struktur Repository

```
Eksperimen_SML_Nurus-Safa-ah/
├── .github/
│   └── workflows/
│       └── main.yml                        # Pipeline otomasi preprocessing
├── preprocessing/
│   ├── Eksperimen_Nurus_Safa'ah.ipynb      # EDA dan eksperimen preprocessing
│   ├── automate_nurus_safaah.py            # Skrip preprocessing otomatis
│   └── telco-churn_preprocessing.csv       # Data bersih (hasil)
└── telco-churn_raw.csv                     # Data mentah
```

## Cara Menjalankan

```bash
git clone https://github.com/NurusSafaah/Eksperimen_SML_Nurus-Safa-ah.git
cd Eksperimen_SML_Nurus-Safa-ah

pip install pandas scikit-learn
python preprocessing/automate_nurus_safaah.py
```

Hasilnya tersimpan di `preprocessing/telco-churn_preprocessing.csv`. Untuk membuka notebook, pasang juga `jupyter`, `matplotlib`, `seaborn`, dan `numpy`.

## Hubungan dengan Repository Lain

```
Eksperimen_SML_Nurus-Safa-ah          Workflow-CI
(data mentah → data bersih)   ───►   (latih model + MLflow + Docker)
```

## Teknologi

Python 3.9 · pandas · scikit-learn · matplotlib · seaborn · Jupyter · GitHub Actions

## Penulis

**Nurus Safa'ah**, Mahasiswa S1 Sistem Informasi, Universitas Negeri Surabaya
GitHub: [@NurusSafaah](https://github.com/NurusSafaah)
