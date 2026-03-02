import pandas as pd
import numpy as np

np.random.seed(42)
df = pd.read_csv('Data/dataset_kelulusan_mahasiswa_repair.csv')

# ====================================================================
# MEMBUAT LABEL TARGET YANG REALISTIS
# Logika: skor kelulusan dihitung dari kombinasi fitur-fitur akademik
# Semakin tinggi skor -> semakin besar peluang lulus
# ====================================================================

# Normalisasi fitur ke skala 0-1
ipk_norm = (df['IPK'] - 2.0) / (4.0 - 2.0)
ips_rata_norm = (df['IPS Rata-rata'] - 2.0) / (4.0 - 2.0)
ips_akhir_norm = (df['IPS Semester Akhir'] - 2.0) / (4.0 - 2.0)
ips_tren_norm = (df['IPS Tren'] - (-2.0)) / (2.0 - (-2.0))
mk_gagal_norm = 1 - (df['Mata Kuliah Tidak Lulus'] / 5.0)
cuti_norm = 1 - (df['Jumlah Cuti Akademik'] / 2.0)
semester_norm = 1 - ((df['Jumlah Semester'] - 7) / (14 - 7))

# Encoding kategorikal
kehadiran_score = df['Kategori Kehadiran'].map({'Tinggi': 1.0, 'Sedang': 0.5, 'Rendah': 0.0})
pekerjaan_score = df['Pekerjaan Sambil Kuliah'].map({'Tidak': 0.6, 'Ya': 0.4})

# Skor kelulusan (weighted combination)
skor = (
    0.25 * ipk_norm +
    0.15 * ips_rata_norm +
    0.10 * ips_akhir_norm +
    0.08 * ips_tren_norm +
    0.15 * mk_gagal_norm +
    0.07 * cuti_norm +
    0.08 * semester_norm +
    0.07 * kehadiran_score +
    0.05 * pekerjaan_score
)

# Tambahkan noise agar tidak terlalu deterministik
noise = np.random.normal(0, 0.08, size=len(df))
skor_noisy = skor + noise

# Threshold: ~55% lulus, 45% tidak lulus
threshold = np.percentile(skor_noisy, 45)
df['Status Kelulusan'] = (skor_noisy >= threshold).astype(int)

# === HASIL ===
print('=== DISTRIBUSI TARGET BARU ===')
dist = df['Status Kelulusan'].value_counts()
print(dist)
pct_lulus = df['Status Kelulusan'].mean() * 100
print(f'\nPersentase Lulus: {pct_lulus:.1f}%')

# Korelasi
numeric_cols = df.select_dtypes(include=[np.number]).columns
corr = df[numeric_cols].corr()['Status Kelulusan'].drop('Status Kelulusan')
corr = corr.reindex(corr.abs().sort_values(ascending=False).index)
print('\n=== KORELASI DENGAN TARGET BARU ===')
print(corr.round(4))

# Rata-rata per kelas
print('\n=== RATA-RATA PER KELAS ===')
means = df.groupby('Status Kelulusan')[numeric_cols.drop('Status Kelulusan')].mean().round(4).T
print(means)

# Cek logika
high_ipk = df[df['IPK'] >= 3.5]
low_ipk = df[df['IPK'] < 2.5]
hi_pass = high_ipk['Status Kelulusan'].sum()
lo_fail = (low_ipk['Status Kelulusan'] == 0).sum()
print(f'\n=== CEK LOGIKA ===')
print(f'IPK >= 3.5: {hi_pass}/{len(high_ipk)} lulus ({hi_pass/len(high_ipk)*100:.1f}%)')
print(f'IPK < 2.5 : {lo_fail}/{len(low_ipk)} tidak lulus ({lo_fail/len(low_ipk)*100:.1f}%)')

# Simpan
df.to_csv('Data/dataset_kelulusan_mahasiswa_repair.csv', index=False)
print('\nDataset berhasil disimpan ke Data/dataset_kelulusan_mahasiswa_repair.csv')
