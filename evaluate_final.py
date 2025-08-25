import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

PREDICTIONS_FILE = 'january_prediction.csv' 
GROUND_TRUTH_FILE = 'traffic_density_202501.csv'

def main():
    print(" *"*10)
    print("NİHAİ TAHMİN DEĞERLENDİRME SÜRECİ: ")
    print(" *"*10)

    # Adım 1: Tahmin dosyasını ve gerçek veri dosyasını yükle
    try:
        df_predictions = pd.read_csv(PREDICTIONS_FILE)
        df_predictions['DATE_TIME'] = pd.to_datetime(df_predictions['DATE_TIME'])

        df_truth = pd.read_csv(GROUND_TRUTH_FILE)
        df_truth.columns = df_truth.columns.str.strip()
        df_truth['DATE_TIME'] = pd.to_datetime(df_truth['DATE_TIME'])
    except FileNotFoundError as e:
        print(f"HATA: Gerekli dosyalardan biri bulunamadı -> {e}.")
        return

    # Adım 2: SADECE DOĞRU ZAMAN ARALIĞINI FİLTRELE
    # Tahmin dosyanızda sadece 1 Ocak 00:00 verisinin doğru olduğunu biliyoruz.
    target_time = pd.to_datetime('2025-01-01 00:00:00')
    
    df_predictions_filtered = df_predictions[df_predictions['DATE_TIME'] == target_time].copy()
    df_truth_filtered = df_truth[df_truth['DATE_TIME'] == target_time].copy()
    
    if df_predictions_filtered.empty:
        print("HATA: Tahmin dosyasında '2025-01-01 00:00:00' için veri bulunamadı.")
        return
        
    print(f"Değerlendirme için {target_time} anına ait {len(df_predictions_filtered)} adet tahmin bulundu.")

    # Adım 3: Gerçek veri dosyasına "Gerçek Yoğunluk" sütununu ekle
    df_truth_filtered['GERCEK_YOGUNLUK'] = df_truth_filtered['NUMBER_OF_VEHICLES'] / (df_truth_filtered['AVERAGE_SPEED'] + 1)

    # Adım 4: Filtrelenmiş tahminler ile gerçek verileri birleştirdim
    # Sütun isimlerini güncelledim
    df_predictions_filtered.rename(columns={
        'PREDICTED_SPEED': 'TAHMINI_HIZ',
        'PREDICTED_NUMBEROF_VEHICLE': 'TAHMINI_ARAC_SAYISI',
        'TAHMINI_YOGUNLUK': 'TAHMINI_YOGUNLUK'
    }, inplace=True)
    
    df_merged = pd.merge(
        df_predictions_filtered, 
        df_truth_filtered[['DATE_TIME', 'GEOHASH', 'AVERAGE_SPEED', 'NUMBER_OF_VEHICLES', 'GERCEK_YOGUNLUK']], 
        on=['DATE_TIME', 'GEOHASH']
    )
    
    if df_merged.empty:
        print("\nHATA: Filtrelenmiş tahminler ile gerçek veriler arasında eşleşen kayıt bulunamadı.")
        return

    # Adım 5: Performans metriklerinin her bir hedef için ayrı ayrı hesaplanması
    print("\n--- 1 SAATLİK TAHMİN PERFORMANSI (OCAK 1, 00:00) ---")

    # --- HIZ PERFORMANSI ---
    mae_speed = mean_absolute_error(df_merged['AVERAGE_SPEED'], df_merged['TAHMINI_HIZ'])
    r2_speed = r2_score(df_merged['AVERAGE_SPEED'], df_merged['TAHMINI_HIZ'])
    print("\n1. Hız Tahmin Performansı:")
    print(f"   Ortalama Mutlak Hata (MAE): {mae_speed:.4f} km/s")
    print(f"   R-Kare (R²) Skoru: {r2_speed:.4f}")

    # --- ARAÇ SAYISI PERFORMANSI ---
    mae_vehicle = mean_absolute_error(df_merged['NUMBER_OF_VEHICLES'], df_merged['TAHMINI_ARAC_SAYISI'])
    r2_vehicle = r2_score(df_merged['NUMBER_OF_VEHICLES'], df_merged['TAHMINI_ARAC_SAYISI'])
    print("\n2. Araç Sayısı Tahmin Performansı:")
    print(f"   Ortalama Mutlak Hata (MAE): {mae_vehicle:.4f} araç")
    print(f"   R-Kare (R²) Skoru: {r2_vehicle:.4f}")

    # --- TRAFİK YOĞUNLUĞU PERFORMANSI ---
    mae_density = mean_absolute_error(df_merged['GERCEK_YOGUNLUK'], df_merged['TAHMINI_YOGUNLUK'])
    r2_density = r2_score(df_merged['GERCEK_YOGUNLUK'], df_merged['TAHMINI_YOGUNLUK'])
    print("\n3. Nihai Trafik Yoğunluğu Tahmin Performansı:")
    print(f"   Ortalama Mutlak Hata (MAE): {mae_density:.4f} (Yoğunluk Puanı)")
    print(f"   R-Kare (R²) Skoru: {r2_density:.4f}")
    
    print("\n" + " *"*10)
    print("DEĞERLENDİRME TAMAMLANDI.")


    sns.set_style("whitegrid")

    # Hız için Saçılım Grafiği
    plt.figure(figsize=(8, 8))
    sns.scatterplot(x=df_merged['AVERAGE_SPEED'], y=df_merged['TAHMINI_HIZ'], alpha=0.6)
    plt.plot([df_merged['AVERAGE_SPEED'].min(), df_merged['AVERAGE_SPEED'].max()], [df_merged['AVERAGE_SPEED'].min(), df_merged['AVERAGE_SPEED'].max()], color='red', linestyle='--')
    plt.title('Hız Tahmin Performansı (Gerçek vs. Tahmin)', fontsize=16)
    plt.xlabel('Gerçek Ortalama Hız (km/s)', fontsize=12)
    plt.ylabel('Tahmin Edilen Ortalama Hız (km/s)', fontsize=12)
    plt.savefig('ocak_hiz_karsilastirma.png', dpi=150)
    plt.close()

    # Araç Sayısı için Saçılım Grafiği
    plt.figure(figsize=(8, 8))
    sns.scatterplot(x=df_merged['NUMBER_OF_VEHICLES'], y=df_merged['TAHMINI_ARAC_SAYISI'], alpha=0.6)
    plt.plot([df_merged['NUMBER_OF_VEHICLES'].min(), df_merged['NUMBER_OF_VEHICLES'].max()], [df_merged['NUMBER_OF_VEHICLES'].min(), df_merged['NUMBER_OF_VEHICLES'].max()], color='red', linestyle='--')
    plt.title('Araç Sayısı Tahmin Performansı (Gerçek vs. Tahmin)', fontsize=16)
    plt.xlabel('Gerçek Araç Sayısı', fontsize=12)
    plt.ylabel('Tahmin Edilen Araç Sayısı', fontsize=12)
    plt.savefig('ocak_arac_karsilastirma.png', dpi=150)
    plt.close()

    # Yoğunluk için Saçılım Grafiği
    plt.figure(figsize=(8, 8))
    sns.scatterplot(x=df_merged['GERCEK_YOGUNLUK'], y=df_merged['TAHMINI_YOGUNLUK'], alpha=0.6)
    plt.plot([df_merged['GERCEK_YOGUNLUK'].min(), df_merged['GERCEK_YOGUNLUK'].max()], [df_merged['GERCEK_YOGUNLUK'].min(), df_merged['GERCEK_YOGUNLUK'].max()], color='red', linestyle='--')
    plt.title('Trafik Yoğunluğu Tahmin Performansı (Gerçek vs. Tahmin)', fontsize=16)
    plt.xlabel('Gerçek Yoğunluk', fontsize=12)
    plt.ylabel('Tahmin Edilen Yoğunluk', fontsize=12)
    plt.savefig('ocak_yogunluk_karsilastirma.png', dpi=150)
    plt.close()
    

if __name__ == "__main__":
    main()

