# WeldInspect AI

**Klasifikasi cacat pengelasan dari citra radiografi dengan WeldLite-CNN dan MobileNetV4 Conv Small.**

WeldInspect AI membandingkan ketepatan klasifikasi dan biaya komputasi dua pipeline *deep learning* pada empat kelas radiograf. Pada validasi berbasis kelompok sumber, **WeldLite-CNN Hybrid** mencapai **92,07% Macro F1** dengan **46,54 juta MACs**. **MobileNetV4 Conv Small** mencapai **92,51% Macro F1** dengan **184,73 juta MACs**. Selisih **0,44 poin persentase** itu disertai kebutuhan hampir **4 kali MACs**.

[Dataset](#dataset-dan-audit-kebocoran) · [Model](#model-dan-pelatihan) · [Hasil](#hasil-validasi) · [Analisis kesalahan](#analisis-kesalahan) · [Notebook](#menjalankan-notebook)

![Diagram alur WeldInspect AI dari radiograf, audit duplikasi, pembagian kelompok, pelatihan, dan evaluasi](figures/alur_penelitian.png)

## Dataset dan audit kebocoran

[RIAWELC](https://github.com/stefyste/RIAWELC) berisi potongan citra radiografi pengelasan. Pada arsip yang diperiksa proyek, seluruh **24.407** citra berupa PNG grayscale berukuran **227 × 227 piksel**. Kedua model memakai masukan **224 × 224 piksel**.

![Contoh radiograf untuk kelas retak, porositas, penetrasi tidak lengkap, dan tanpa cacat](figures/sampel_radiografi.png)

Audit piksel menemukan bahwa **2.443 dari 2.443 citra test asli** memiliki padanan identik di training asli. Proyek mengeluarkan **2.514 salinan piksel identik**, lalu membagi ulang **21.893** citra berdasarkan kelompok sumber yang diturunkan dari nama file. Pemeriksaan pada split baru mencatat nol overlap hash dan ID kelompok untuk kriteria audit yang diterapkan.

| Kelas dan label | Training | Validasi | Test | Total |
|---|---:|---:|---:|---:|
| Retak — `crack` | 5.222 | 894 | 700 | 6.816 |
| Penetrasi tidak lengkap — `lack_of_penetration` | 2.391 | 688 | 922 | 4.001 |
| Tanpa cacat — `no_defect` | 3.824 | 855 | 717 | 5.396 |
| Porositas — `porosity` | 3.900 | 804 | 976 | 5.680 |
| **Jumlah citra** | **15.337** | **3.241** | **3.315** | **21.893** |
| **Kelompok sumber** | **19** | **4** | **6** | **29** |

![Distribusi kelas per split pada RIAWELC_CLEAN_V1](figures/distribusi_bersih.png)

[Lihat matriks overlap split asli](figures/audit_overlap.png) · [Lihat distribusi data asli](figures/distribusi_awal.png)

## Model dan pelatihan

| Komponen | WeldLite-CNN Hybrid D | MobileNetV4 Conv Small |
|---|---|---|
| Inisialisasi | Dilatih dari awal | Bobot pralatih ImageNet dari timm |
| Masukan | Grayscale 1 × 224 × 224, skala 0–1 | Grayscale direplikasi ke 3 × 224 × 224, normalisasi ImageNet |
| Strategi | Augmentasi training dan *cross-entropy* berbobot | Augmentasi training, bobot kelas yang diperlunak, dan *label smoothing* 0,03 |
| Pelatihan | 10 epoch | 3 epoch *head*, 12 parsial, dan 11 penuh |
| Seleksi checkpoint | Macro F1 validasi | Macro F1 validasi, dengan loss sebagai pemecah seri |

Kedua eksperimen utama memakai **PyTorch**, **Google Colab**, **Tesla T4**, **batch 32**, dan **seed 42**. WeldLite-CNN memakai konvolusi separabel *depthwise*, satu tahap pemurnian residual, dan *global average pooling* sebelum menghasilkan empat logit. MobileNetV4 memakai checkpoint `mobilenetv4_conv_small.e2400_r224_in1k` dengan pembukaan lapisan bertahap.

![Arsitektur WeldLite-CNN dari input satu kanal hingga empat logit](figures/arsitektur_weldlite.png)

[Pratinjau augmentasi WeldLite](figures/augmentasi_weldlite.png) · [Tahapan fine-tuning MobileNetV4](figures/fase_mobilenetv4.png)

## Hasil validasi

| Metrik | WeldLite-CNN Hybrid D | MobileNetV4 Conv Small |
|---|---:|---:|
| Akurasi | 92,16% | **92,69%** |
| Macro F1 | 92,07% | **92,51%** |
| *Balanced accuracy* | 92,45% | **92,78%** |
| *Cross-entropy loss* | 0,2567 | 0,2533 |
| ROC-AUC makro OvR | Belum tersedia | 0,9878 |
| Selisih Macro F1 training bersih–validasi | 7,13 poin persentase | 7,40 poin persentase |
| Epoch terbaik / total | 10 / 10 | 20 / 26 |
| Parameter | 56.164 | 2.498.148 |
| MACs per citra | 46,54 juta | 184,73 juta |
| FLOPs estimasi per citra | 93,08 juta | 369,46 juta |
| Ukuran berkas bobot | 0,2499 MiB | 9,7102 MiB |
| Durasi run tercatat | 11,93 menit | 47,88 menit |
| Puncak alokasi memori GPU saat training | 451,67 MiB | 329,93 MiB |

![Kompromi Macro F1 validasi dan MACs untuk WeldLite-CNN dan MobileNetV4](figures/tradeoff.png)

WeldLite-CNN Hybrid memakai **97,75% lebih sedikit parameter** dan **74,81% lebih sedikit MACs** dibanding MobileNetV4. MACs mencakup operasi Conv2d dan Linear. FLOPs diestimasi sebagai dua operasi per MAC. Durasi dan alokasi memori berasal dari run training, dengan anggaran epoch dan beban pemantauan yang berbeda. Latensi inferensi pada perangkat target belum diukur.

### Kurva pembelajaran

**WeldLite-CNN.** Skenario Hybrid D meningkatkan Macro F1 validasi dari **91,39%** pada baseline A menjadi **92,07%**. D menambahkan augmentasi dan pembobotan sekaligus. Kontribusi masing-masing teknik memerlukan percobaan terpisah.

![Kurva asli training, validasi, dan biaya komputasi WeldLite-CNN Hybrid D](figures/kurva_weldlite_d.png)

**MobileNetV4.** Validation loss terendah terjadi pada **epoch 10 (0,2364)**. Checkpoint **epoch 20** dipilih karena Macro F1 tertinggi. Training berhenti di **epoch 26** melalui *early stopping*. Setelah penurunan pada fase awal, kurva training bersih dan validasi tetap berjarak, dan Macro F1 validasi berfluktuasi.

![Kurva asli loss, akurasi, Macro F1, dan learning rate MobileNetV4 selama 26 epoch](figures/kurva_mobilenetv4.png)

Kurva WeldLite D merekam batch training teraugmentasi saat optimisasi. Kurva MobileNetV4 menggunakan subset training bersih tetap berisi **1.536 citra** dalam mode evaluasi. Selisih Macro F1 pada tabel utama dihitung dari evaluasi **seluruh** training bersih pada checkpoint terpilih.

## Analisis kesalahan

| Kelas | Jumlah validasi | Recall WeldLite-D | Recall MobileNetV4 |
|---|---:|---:|---:|
| `crack` | 894 | 80,54% | **84,12%** |
| `lack_of_penetration` | 688 | **94,48%** | 91,86% |
| `no_defect` | 855 | **100,00%** | 99,88% |
| `porosity` | 804 | 94,78% | **95,27%** |

Retak adalah kelas dengan jumlah citra training terbesar dan recall terendah pada kedua model. MobileNetV4 menemukan **752 dari 894** citra retak. Dari **142** yang terlewat, **78** diprediksi sebagai penetrasi tidak lengkap, **36** sebagai porositas, dan **28** sebagai tanpa cacat.

![Matriks kebingungan dan recall per kelas MobileNetV4 pada split validasi](figures/evaluasi_mobilenetv4.png)

![Kurva ROC one-vs-rest untuk empat kelas MobileNetV4, dihitung dari probabilitas asli](figures/roc_mobilenetv4.png)

Pada MobileNetV4, akurasi empat kelompok validasi berkisar **84,47–97,76%**. Komposisi kelas berbeda antarkelompok. Sebagai contoh, grup `rrt-28r` hanya memuat penetrasi tidak lengkap dan porositas, sedangkan grup `rrt-88r` memuat **749 dari 894** citra retak validasi.

## Menjalankan notebook

| Berkas | Isi |
|---|---|
| `deep_learnin_g_aqil.ipynb` | Ekstraksi RIAWELC, EDA, deduplikasi, pembagian berbasis kelompok, pipeline PyTorch, arsitektur WeldLite, serta percobaan pendahuluan MobileNetV3Small. |
| `DL_aqillll.ipynb` | Verifikasi proyek dan dataset, transfer learning MobileNetV4, evaluasi validasi, dan ekspor konteks. |
| `REPORT_CONTEXT_20261202_025932.zip` | Konfigurasi, ringkasan eksperimen, riwayat epoch, prediksi validasi MobileNetV4, dan grafik. |

1. Buka notebook di [Google Colab](https://colab.research.google.com/) dan hubungkan Google Drive. Path bawaan proyek adalah `/content/drive/MyDrive/WeldInspect_AI`.
2. Untuk memeriksa data dari awal, gunakan bagian persiapan, EDA, dan *cleaning* pada notebook pertama dengan `RIAWELC.zip`.
3. Untuk menjalankan eksperimen MobileNetV4, gunakan runtime GPU dan siapkan arsip `02_DATA_PREPARATION/dataset/RIAWELC_CLEAN_V1.zip`, manifest `02_DATA_PREPARATION/metadata/dataset_manifest.csv`, konfigurasi `03_DATA_PIPELINE/config/pipeline_config.json`, serta modul pipeline dan training dari proyek. Jalankan sel verifikasi sebelum sel training. ZIP konteks hanya menyertakan artefak dan sebagian kode, sehingga arsip data, manifest lengkap, dan checkpoint perlu diambil dari penyimpanan proyek.

Sumber angka utama di ZIP adalah `benchmark_results.csv` dan `validation_class_recall.csv` untuk WeldLite, serta `model_summary.json`, `history.csv`, `confusion_matrix.csv`, dan `validation_predictions.csv` pada run MobileNetV4 `MNV4_MAIN_20261202_014840_538999`.

## Cakupan hasil

- Metrik utama berasal dari **3.241 citra validasi**. Split test terpisah berisi **3.315 citra** dan belum dievaluasi. Validasi eksternal belum dilakukan.
- Hasil berasal dari satu *seed* dan empat kelompok validasi. Identitas grup berasal dari nama file. Identitas radiograf fisik dan pemetaan label semantik belum diverifikasi secara independen.
- Kedua model memakai split yang sama, dengan perbedaan pada inisialisasi, jumlah kanal, augmentasi, regularisasi, dan jumlah epoch. Hasil menunjukkan performa konfigurasi yang diuji. Eksperimen MobileNetV3Small V1, V2, dan kalibrasi BatchNorm di CPU merupakan tahap pendahuluan.

## Rujukan proyek

- Totino, Spagnolo, dan Perri (2023). [RIAWELC: A Novel Dataset of Radiographic Images for Automatic Weld Defects Classification](https://doi.org/10.53375/ijecer.2023.320).
- Qin dkk. [MobileNetV4: Universal Models for the Mobile Ecosystem](https://doi.org/10.1007/978-3-031-73661-2_5).
- timm. [Kartu model `mobilenetv4_conv_small.e2400_r224_in1k`](https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k).
