Ya, sekarang kita sudah bisa bikin **ringkasan eksperimen hari ini yang cukup kuat** karena setup lama dan setup baru sudah punya calibration chain yang relatif lengkap.

## 1. Perbandingan setup lama vs setup baru

| Parameter           |                Setup lama |                     Setup baru |          Perubahan |
| ------------------- | ------------------------: | -----------------------------: | -----------------: |
| Jarak kerja kamera  |                    ~60 cm |                      ~25–30 cm | Kamera lebih dekat |
| Resolusi kamera     |                 3840×2160 |                      3840×2160 |               Sama |
| Local scale         |        ~0.197–0.198 mm/px |              **~0.1197 mm/px** |   Lebih kecil ~39% |
| Sampling density    |                ~5.1 px/mm |                **~8.35 px/mm** |          Naik ~65% |
| Small hole di image |                    ~40 px |                     **~66 px** |  ~1.6× lebih besar |
| Large hole di image |                    ~75 px |                    **~124 px** | ~1.65× lebih besar |
| Pipeline            | intrinsic + undistort + H | intrinsic + undistort + H baru |        Sama konsep |
| Backlight           |                      Sama |                           Sama |               Sama |

Jadi perubahan utamanya bukan sensor baru atau algoritma baru.

> **Objek sekarang memakai jauh lebih banyak pixel dari sensor 4K yang sama.**

---

# 2. Perbandingan langsung terhadap VMS

Reference VMS yang kita pakai:

| Hole  |           VMS |
| ----- | ------------: |
| Small |  **7.796 mm** |
| Large | **14.637 mm** |

### Pixel method

| Hole  | Setup lama |   Error vs VMS |  Setup baru |   Error vs VMS |     Improvement error |
| ----- | ---------: | -------------: | ----------: | -------------: | --------------------: |
| Small |     8.0042 | **+0.2082 mm** |  **7.9098** | **+0.1138 mm** | **45.3% lebih kecil** |
| Large |    14.8632 | **+0.2262 mm** | **14.8350** | **+0.1980 mm** | **12.5% lebih kecil** |

Hasil setup baru pixel berasal dari 30-frame measurement: small **7.9098 ± 0.0036 mm** dan large **14.8350 ± 0.0023 mm**. 

Jadi untuk pixel baseline:

$$
\boxed{\text{Setup baru lebih dekat ke VMS pada kedua hole}}
$$

Tetapi improvement small jauh lebih besar daripada large.

---

## 3. Subpixel terhadap VMS

| Hole  | Setup lama |   Error vs VMS |  Setup baru |   Error vs VMS |     Improvement error |
| ----- | ---------: | -------------: | ----------: | -------------: | --------------------: |
| Small |     8.1525 | **+0.3565 mm** |  **7.9991** | **+0.2031 mm** | **43.0% lebih kecil** |
| Large |    15.0411 | **+0.4041 mm** | **14.9185** | **+0.2815 mm** | **30.3% lebih kecil** |

Setup baru subpixel repeatability:

* Small: **7.9991 ± 0.0021 mm**
* Large: **14.9185 ± 0.0017 mm** 

Ini juga membaik terhadap VMS dibanding setup lama.

Tapi tetap:

> **Pixel contour masih lebih dekat ke VMS dibanding subpixel.**

Itu belum membuktikan pixel adalah physical edge yang paling benar, karena kita sudah tahu integer contour punya inward bias.

---

# 4. Spatial calibration juga membaik

Setup lama setelah undistortion kira-kira:

| Metric            |          Lama |           Baru |     Improvement |
| ----------------- | ------------: | -------------: | --------------: |
| Global MAE        |    ~0.1000 mm |  **0.0711 mm** |          ~28.9% |
| Global RMSE       |    ~0.1281 mm |  **0.0883 mm** |          ~31.1% |
| Mean signed error | sekitar kecil | **+0.0040 mm** | hampir unbiased |

Setup baru spatial validation menghasilkan:

* MAE **0.0711 mm**
* RMSE **0.0883 mm**
* mean signed error **+0.0040 mm**
* max absolute **0.2510 mm** 

Yang sangat menarik adalah regional MAE-nya sekarang cukup uniform:

```text
TOP_LEFT     0.0690
TOP_RIGHT    0.0701
CENTER       0.0740
BOTTOM_LEFT  0.0811
BOTTOM_RIGHT 0.0691
CUSTOM       0.0685 mm
```

Jadi masalah besar spatial inconsistency di setup awal sudah jauh lebih terkendali.

---

# 5. Local metric validation

Ini juga sekarang lebih kuat karena bukan cuma 7–9 pair lagi.

### Setup lama

Sekitar:

$$
MAE\approx0.098\text{ mm}
$$

untuk 35 mm references.

### Setup baru

29 accepted local pairs:

$$
\boxed{MAE=0.0648\text{ mm}}
$$

$$
RMSE=0.0803\text{ mm}
$$

$$
Mean\ signed=+0.0452\text{ mm}
$$

dengan:

$$
scale_X=0.1196...
$$

$$
scale_Y=0.1198...
$$



Jadi local metric MAE turun kira-kira:

$$
0.0983\rightarrow0.0648
$$

sekitar **34% improvement**.

---

# 6. Repeatability pixel juga membaik

| Hole  | Setup lama std | Setup baru std | Improvement |
| ----- | -------------: | -------------: | ----------: |
| Small |      0.0070 mm |  **0.0036 mm** |        ~49% |
| Large |      0.0057 mm |  **0.0023 mm** |        ~60% |

Ini significant.

Jadi kamera lebih dekat bukan cuma membuat satu angka lebih cocok dengan VMS.

Measurement juga menjadi lebih stabil frame-to-frame.

---

# 7. Efek pixel → subpixel ikut mengecil

Ini juga mendukung hipotesis sampling.

Setup lama, pixel→subpixel menambah diameter kira-kira:

Small:

$$
8.1525-8.0042
=
0.1483\text{ mm}
$$

Large:

$$
15.0411-14.8632
=
0.1779\text{ mm}
$$

Setup baru:

Small:

$$
7.9991-7.9098
=
\boxed{0.0893\text{ mm}}
$$

Large:

$$
14.9185-14.8350
=
\boxed{0.0835\text{ mm}}
$$

Kenapa?

Karena dulu:

$$
1px\approx0.198mm
$$

sekarang:

$$
1px\approx0.120mm
$$

Jadi error/offset beberapa fraction of pixel menghasilkan efek fisik yang lebih kecil.

Diagnostics terbaru memang menunjukkan diameter small sekitar **66 px**, large sekitar **124 px**, dengan subpixel correction sekitar 0.72 dan 0.68 px.  

---

# 8. Kesimpulan utama hipotesis kamu

Hipotesis kamu sebelumnya:

> “Mungkin kamera sebenarnya punya resolusi cukup, tetapi karena terlalu jauh, hole cuma mendapat sedikit pixel. Daripada langsung menggunakan SR, kenapa kamera tidak didekatkan?”

Data hari ini **mendukung hipotesis itu**.

Kita menaikkan sampling kira-kira:

$$
5.1\rightarrow8.35\ px/mm
$$

tanpa Super Resolution.

Dan terjadi:

* spatial calibration membaik,
* local metric calibration membaik,
* repeatability pixel membaik,
* pixel→subpixel physical offset mengecil,
* agreement terhadap VMS membaik pada kedua hole.

Jadi kita sekarang cukup aman mengatakan:

> **Native spatial sampling merupakan salah satu faktor penting dalam performa dimensional measurement sistem ini.**

Tetapi belum boleh bilang:

> “Pixel resolution adalah satu-satunya penyebab mismatch.”

Karena large hole masih punya bias cukup besar.

---

# 9. Residual error yang masih belum terjawab

Walaupun setup sudah lebih baik, pixel baseline masih:

Small:

$$
+0.1138\text{ mm}
$$

Large:

$$
+0.1980\text{ mm}
$$

Sedangkan subpixel:

Small:

$$
+0.2031\text{ mm}
$$

Large:

$$
+0.2815\text{ mm}
$$

Jadi masih ada systematic positive disagreement terhadap VMS.

Ini berarti masih ada contributor lain.

Kandidat yang belum selesai diuji:

| Kandidat                                      | Status                                        |
| --------------------------------------------- | --------------------------------------------- |
| Lens distortion                               | ✅ terbukti contributor besar, sudah dikoreksi |
| Homography spatial inconsistency              | ✅ jauh membaik                                |
| Local metric mapping                          | ✅ membaik, residual masih ada                 |
| Low spatial sampling                          | ✅ sekarang terbukti berkontribusi             |
| Integer contour quantization                  | ✅ terbukti                                    |
| Subpixel estimator salah                      | ❌ evidence tidak mendukung                    |
| Edge definition                               | ✅ sangat berpengaruh                          |
| Hole thickness / taper                        | ⚠️ belum dikuantifikasi                       |
| Parallax / non-telecentric view               | ⚠️ belum diuji penuh                          |
| VMS edge definition                           | ⚠️ belum diketahui                            |
| VMS 3-point vs many-point circle              | ⚠️ belum diuji                                |
| Exact physical hole pairing                   | ⚠️ harus tetap dipastikan                     |
| Calibration target flatness / object flatness | ⚠️ masih potential contributor                |

---

# 10. Edge-definition experiment hari ini juga penting

Sebelum kamera dipindahkan kita menemukan:

Large hole:

$$
span=\boxed{0.2674\text{ mm}}
$$

Small hole:

$$
span=\boxed{0.2918\text{ mm}}
$$

Artinya hanya dengan mengubah **definisi edge yang defensible**, diameter bisa berubah sekitar **0.27–0.29 mm**.

Jadi edge localization adalah faktor sangat besar.

Tetapi semua edge definition yang kita coba masih cenderung lebih besar dari VMS.

Maka kesimpulannya:

> **Edge definition berpengaruh besar, tetapi tidak cukup sendirian untuk menjelaskan discrepancy terhadap VMS.**

---

# 11. Kesimpulan akhir eksperimen hari ini

Kalau mau diringkas dalam satu tabel:

| Temuan                | Kesimpulan                                                  |
| --------------------- | ----------------------------------------------------------- |
| Lens distortion       | Major contributor terhadap spatial inconsistency            |
| Undistortion          | Sangat diperlukan                                           |
| Homography saja       | Tidak cukup untuk wide/distorted lens                       |
| Subpixel synthetic    | Sangat akurat di pixel space                                |
| Subpixel real         | Sangat repeatable, tapi belum lebih dekat ke VMS            |
| Pixel method          | Saat ini menghasilkan VMS agreement terbaik                 |
| Edge definition       | Bisa mengubah diameter ~0.27–0.29 mm                        |
| Kamera jauh           | Membatasi native sampling                                   |
| Kamera didekatkan     | Sampling naik ~65%                                          |
| Local scale           | ~0.198 → ~0.120 mm/px                                       |
| Small pixel VMS error | **0.208 → 0.114 mm**                                        |
| Large pixel VMS error | **0.226 → 0.198 mm**                                        |
| Global spatial MAE    | **~0.100 → 0.071 mm**                                       |
| Local metric MAE      | **~0.098 → 0.065 mm**                                       |
| Pixel repeatability   | Membai k signifikan                                         |
| Residual VMS bias     | Masih ada                                                   |
| Main unresolved issue | Physical/optical edge definition + parallax/taper/reference |

---

## Kesimpulan penelitian sementara

Kalimat yang menurut saya paling tepat untuk mencatat hasil hari ini:

> **Eksperimen menunjukkan bahwa peningkatan native spatial sampling melalui pengurangan working distance kamera meningkatkan performa pengukuran dimensi. Ketika local sampling meningkat dari sekitar 5.1 px/mm menjadi 8.35 px/mm, spatial calibration error, local metric error, repeatability, dan agreement terhadap VMS secara umum membaik. Namun residual systematic positive bias tetap ditemukan, terutama pada hole berdiameter besar. Dengan demikian, keterbatasan sampling merupakan salah satu sumber error, tetapi bukan satu-satunya. Faktor terkait definisi optical edge, ketebalan/taper hole, parallax dari sistem non-telecentric, serta kesetaraan metode pengukuran dengan VMS masih perlu dievaluasi.**

Dan satu temuan yang menurut saya sangat bernilai:

> **Hari ini kita berhasil menunjukkan bahwa kamera 4K yang sebelumnya terlihat “kurang presisi” ternyata belum memanfaatkan resolusi spasialnya secara optimal karena working distance terlalu besar. Mendekatkan kamera memperbesar feature secara native dan memberikan improvement nyata tanpa perlu menggunakan Super Resolution terlebih dahulu.**

Itu bukan berarti SR tidak berguna. Justru sekarang kamu punya dasar eksperimen untuk mengatakan: **optimasi optical/native sampling harus diuji lebih dahulu sebelum computational super-resolution ditambahkan.**
