import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder

INPUT_PATH = "../Eksperimen_SML_Nurus-Safa'ah/telco-churn_raw.csv"
OUTPUT_DIR = "preprocessing"
OUTPUT_FILE = "telco-churn_preprocessing.csv"

def load_data(path):
    """Membaca data dari file CSV dengan handling path yang fleksibel."""
    # Cek path, jika tidak ketemu coba cari dari root directory
    if not os.path.exists(path):
        # Coba cek path alternatif jika dijalankan dari root
        alt_path = path.replace("../", "")
        if os.path.exists(alt_path):
            path = alt_path
        else:
            raise FileNotFoundError(f"[ERROR] File tidak ditemukan di: {path}")
    
    print(f"[INFO] Loading data from {path}...")
    return pd.read_csv(path)

def preprocess_data(df):
    """Melakukan pipeline pembersihan dan preprocessing data."""
    print("[PROCESS] Starting preprocessing pipeline...")
    
    # 1. Hapus Duplikat
    initial_rows = len(df)
    df = df.drop_duplicates()
    dropped_rows = initial_rows - len(df)
    if dropped_rows > 0:
        print(f"   - Menghapus {dropped_rows} baris duplikat.")
    
    # 2. Handling Missing Values pada TotalCharges
    # Masalah spesifik dataset Telco: Spasi kosong " " diubah jadi NaN lalu jadi 0
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(0, inplace=True)
    print("   - Fixed missing values (spasi) di kolom TotalCharges.")
    
    # 3. Hapus Kolom Identitas (Tidak berguna untuk prediksi)
    if 'customerID' in df.columns:
        df = df.drop(['customerID'], axis=1)
        print("   - Kolom 'customerID' dihapus.")
        
    # 4. Encoding Variabel Kategorikal
    categorical_cols = df.select_dtypes(include=['object']).columns
    count_cat = len(categorical_cols)
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
    
    print(f"   - Melakukan Label Encoding pada {count_cat} kolom kategorikal.")
    
    # ==========================================
    # VALIDASI KUALITAS DATA (Quality Check)
    # ==========================================
    total_missing = df.isnull().sum().sum()
    if total_missing > 0:
        print(f"[WARNING] Masih ditemukan {total_missing} nilai kosong (NaN)!")
        # Tampilkan kolom mana yang bermasalah
        print(df.columns[df.isnull().any()])
    else:
        print("[SUCCESS] Validasi Sukses: Data bersih (0 Missing Values).")

    return df

def save_data(df, output_dir, output_file):
    """Menyimpan data hasil olahan ke CSV."""
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_file)
    df.to_csv(output_path, index=False)
    print(f"[SAVED] Data bersih disimpan di: {output_path}")

def main():
    try:
        # 1. Load
        df = load_data(INPUT_PATH)
        
        # 2. Preprocess & Validate
        df_clean = preprocess_data(df)
        
        # 3. Preview (Head saja, tanpa info)
        print("\n" + "="*50)
        print("PREVIEW DATA BERSIH (5 Baris Pertama):")
        print("="*50)
        pd.set_option('display.max_columns', None) # Agar semua kolom terlihat
        print(df_clean.head())
        print("="*50 + "\n")

        # 4. Save
        save_data(df_clean, OUTPUT_DIR, OUTPUT_FILE)
        
    except Exception as e:
        print(f"[ERROR] Terjadi Kesalahan: {e}")

if __name__ == "__main__":
    main()