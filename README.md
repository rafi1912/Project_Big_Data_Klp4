# Sistem Big Data — Deteksi Akun Bot/Spam Media Sosial

Prototipe pipeline end-to-end (Spark + MongoDB + Streamlit) untuk proyek Teknologi Big Data.

```
Landing (CSV mentah) → Ingestion (Spark batch, manifest sha256) → Bronze (Parquet)
  → Processing (Spark: dedup, label 0/1, fitur teks/waktu) → Silver → Gold (agregat, EDA)
  → Modeling (Spark MLlib: LogReg / RandomForest / GBT, dipilih di data validasi)
  → Streaming scoring (Structured Streaming, micro-batch)
  → MongoDB (lapisan penyajian) → Dashboard Streamlit  (+ ekspor CSV untuk Power BI)
```

## Struktur kode
Dua jalur pemodelan di atas file mentah yang sama, satu modul bersama, satu runner
(peran tiap jalur: *Dua jalur pemodelan* di bawah).

```
src/common.py   modul bersama kedua jalur: config, Spark, standardize(), helper analisis, MongoDB
src/pipeline/   jalur operasional per tahap: ingest → process → train → load_mongo, plus simulate_feed → stream
src/analysis/   jalur analisis: *_pipeline.py per platform, profile_tracks_utils, twitter_faker_check, synthesis
app/            dashboard Streamlit (hanya membaca MongoDB)
scripts/        unduh dataset, isi database demo, ekspor agregat demo
demo/           data demo yang di-commit: pipeline/ (keluaran batch sintetis) + analysis_aggregates.json
data/           zona data lake (landing, bronze/silver/gold, curated, stream); dibuat saat run, tidak di-commit
outputs/        keluaran jalur analisis: metrik & gambar di-commit, data per akun tidak
config.yaml     dataset, zona data (paths), setelan model
run_all.sh      runner kedua jalur
notebooks/      walkthrough.ipynb: ringkasan proyek dari data sampai dashboard, dengan output
tests/ docs/    test pytest; laporan, metodologi, arsitektur, ADR
```

```bash
bash run_all.sh            # = pipeline: ingest → process → train → load_mongo, semua dataset di data/landing/
bash run_all.sh analysis   # twitter → instagram → facebook → tiktok → synthesis
bash run_all.sh all        # pipeline lalu analysis
```
Satu skrip saja juga bisa, selalu dari root repo: `python src/pipeline/train.py`,
`python src/analysis/twitter_pipeline.py --dataset real`.

**Walkthrough untuk dosen:** [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb) merangkum kedua jalur, hasil per
platform, level risiko, dan streaming. Notebook itu hanya membaca file agregat yang di-commit (tanpa MongoDB, tanpa
`.env`), dan hanya demo Spark kecilnya yang butuh data Instagram di `data/landing/`. Jalankan ulang dengan
`jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb` (paketnya ada di `requirements-dev.txt`).

Nama berbeda, dataset **sama**: kedua jalur membaca file yang sama di `data/landing/<kunci>/`.

| Dataset | Jalur operasional (kunci `config.yaml`) | Jalur analisis (nama track) |
|---|---|---|
| X/Twitter akun nyata (Treiman) | `twitter_human_bots` | `twitter_real` |
| X/Twitter sintetis (kontrol negatif) | `twitter_bot_detection` | `twitter_synthetic` |
| Instagram | `instagram_fake_spammer` | `instagram` |
| Facebook | `facebook_spam` | `facebook` |
| TikTok (tanpa label) | `tiktok_videos` (hanya diunduh, tidak ikut pipeline) | `tiktok` |

## Tech stack
| Lapisan | Teknologi |
|---|---|
| Bahasa | Python 3.12 (versi yang dipakai CI) |
| Pemrosesan batch & streaming | Apache Spark 3.5.3 (PySpark, Spark SQL, Structured Streaming) di atas **Java 17** |
| Machine learning | Spark MLlib (Logistic Regression, Random Forest, GBT) |
| Penyimpanan data lake | Parquet (zona bronze/silver/gold), pyarrow, pandas |
| Dashboard | Streamlit + Plotly |
| Sumber data | Kaggle lewat `kagglehub` (`scripts/download_datasets.py`) |
| Kualitas kode | ruff (lint), pytest (test), GitHub Actions (CI) — lihat [CONTRIBUTING.md](CONTRIBUTING.md) |

## Cara menjalankan
Butuh Python 3.12 (3.10+ seharusnya jalan), **Java 17** (Spark), dan `pip install -r requirements.txt`
(di Colab: `!apt-get -qq install openjdk-17-jdk-headless` lalu `pip install pyspark==3.5.3`).

```bash
cp .env.example .env && chmod 600 .env  # isi user/password MongoDB
docker compose -f deploy/mongodb/docker-compose.yml --env-file .env up -d    # MongoDB (lihat di bawah)
python scripts/download_datasets.py     # unduh ke data/landing/<kunci>/ (butuh kaggle.json), ATAU taruh CSV manual
bash run_all.sh                         # ingest → process → train → muat hasil ke MongoDB
bash run_all.sh analysis                # jalur analisis + sintesis (lihat *Jalur analisis lintas platform*)
python src/pipeline/simulate_feed.py twitter_bot_detection --reset --batches 5 --size 200 --interval 3 &
python src/pipeline/stream.py twitter_bot_detection  # skor micro-batch → MongoDB stream_scores (--once: proses lalu berhenti)
streamlit run app/streamlit_app.py
```
Tanpa Kaggle dan tanpa Spark, dashboard tetap bisa dibuka dengan data demo (lihat *Dashboard*):
`python scripts/seed_demo.py`.
Slug Kaggle yang benar ada di `config.yaml`, dengan tanda hubung (mis. `goyaladi/twitter-bot-detection-dataset`);
slug di dokumen "LINK DATASET" dan notebook EDA lama kehilangan tanda hubung itu sehingga tidak bisa dibuka.
Menambah dataset baru = tambah satu blok di `config.yaml` (label, kolom ID/teks/waktu; kolom ID tidak pernah
menjadi fitur). Kolom label dideteksi otomatis jika `label_column: null`; nilai asli label dicatat di dashboard
→ **verifikasi pemetaan 0/1**.

## Dua jalur pemodelan (penting dibaca sebelum mengutip angka)
Repo ini punya dua jalur pemodelan di atas `data/landing/` yang sama, dengan peran berbeda
([ADR 0006](docs/adr/0006-common-module-and-two-modelling-paths.md)):

| Jalur | Skrip | Prosedur | Peran |
|---|---|---|---|
| **Operasional** | `src/pipeline/`: `ingest.py → process.py → train.py → stream.py` | split 70/15/15, LR/RF/GBT dipilih di data validasi | menjalankan data lake, streaming, dan dashboard |
| **Analisis** | `src/analysis/`: `*_pipeline.py` + `synthesis.py` | split berstrata 80:20 (seed 42), RF + LR, CV di dalam data latih, audit leakage | **menghasilkan setiap angka di [laporan akhir](docs/FINAL_REPORT.md)** |

Angka di halaman *Model & Evaluasi* dashboard berasal dari jalur operasional dan bisa sedikit berbeda dari
laporan. Untuk dikutip, pakai laporan akhir.

## Dokumentasi
- [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md) — laporan akhir lintas platform; temuan per platform:
  [X/Twitter](docs/twitter_findings.md), [Instagram](docs/instagram_findings.md),
  [Facebook](docs/facebook_findings.md), [TikTok](docs/tiktok_findings.md)
- [docs/methodology.md](docs/methodology.md) — tujuh aturan metode yang dipakai semua track
- [docs/architecture.md](docs/architecture.md) — diagram arsitektur (Mermaid) dan peta komponen
- [docs/mongodb_powerbi.md](docs/mongodb_powerbi.md) — koleksi MongoDB dan tabel Power BI
- [docs/adr/](docs/adr/) — keputusan arsitektur (ADR 0001–0008)

`outputs/metrics/*.json` dan `outputs/figures/*.png` yang di-commit adalah hasil run lengkap yang dirujuk
laporan, setelah diperiksa bebas identitas akun. File yang memuat id akun atau id baris
(`cross_platform_comparison.json`, `facebook.json`, `instagram.json`) dan semua keluaran per akun hanya
dibuat ulang secara lokal ([ADR 0007](docs/adr/0007-no-dataset-or-per-account-output.md)).

## Jalur analisis lintas platform
Selain pipeline operasional di atas, `src/analysis/` memuat pipeline analisis per platform yang menghasilkan
angka-angka di laporan. Semuanya membaca file mentah yang sama di `data/landing/<kunci>/` dan menulis
ke `outputs/` (metrik JSON, gambar) serta `outputs/predictions/` (skor per akun, tidak di-commit).

| Skrip | Dataset (`data/landing/…`) | Keluaran utama |
|---|---|---|
| `src/analysis/twitter_faker_check.py` | `twitter_bot_detection` | `outputs/metrics/twitter_synthetic_faker_check.json` (bukti dataset sintetis) |
| `src/analysis/twitter_pipeline.py` | `twitter_bot_detection` (kontrol negatif), `twitter_human_bots` (hasil utama X) | `outputs/metrics/twitter_{synthetic,real}.json`, gambar `outputs/figures/twitter_*.png` |
| `src/analysis/instagram_pipeline.py` | `instagram_fake_spammer` (`train.csv` + `test.csv`, digabung lalu di-split ulang) | `outputs/metrics/instagram.json`, `outputs/figures/instagram_*.png` |
| `src/analysis/facebook_pipeline.py` | `facebook_spam` (kasus peringatan: file urut per label) | `outputs/metrics/facebook.json`, `outputs/figures/facebook_*.png` |
| `src/analysis/tiktok_pipeline.py` | `tiktok_videos` (blok `unlabelled_datasets`, **tanpa label**) | `outputs/metrics/tiktok.json`, `outputs/figures/tiktok_*.png`; profil per author di `outputs/predictions/` |
| `src/analysis/synthesis.py` | keluaran keempat track di atas | perbandingan lintas platform, **level risiko 0–4**, tabel per akun ke `data/curated/` + **MongoDB**, ekspor CSV Power BI ke `outputs/powerbi/` |

```bash
python src/analysis/twitter_faker_check.py      # beberapa detik, tanpa Spark
python src/analysis/twitter_pipeline.py         # ±18 menit (CV 3-fold Random Forest pada 37 ribu akun)
python src/analysis/twitter_pipeline.py --dataset real
python src/analysis/instagram_pipeline.py       # ±4,5 menit (CV berulang, split lottery, learning curve)
python src/analysis/facebook_pipeline.py        # ±3 menit
python src/analysis/tiktok_pipeline.py          # <1 menit; jalankan SETELAH track lain (membaca metriknya)
python src/analysis/synthesis.py                # ±1 menit; butuh MongoDB (lihat di bawah) atau --skip-mongo
```
`bash run_all.sh analysis` menjalankan twitter (kedua dataset) → instagram → facebook → tiktok → synthesis.
`twitter_faker_check.py` tidak ikut: hasilnya sudah di-commit di `outputs/metrics/` dan dibaca `twitter_pipeline.py`.
Prosedurnya sama untuk setiap dataset: split berstrata 80:20 (seed 42), bobot kelas dari data latih,
CV 3-fold di dalam data latih, Random Forest (model utama) dan Logistic Regression (baseline), lalu
satu kali evaluasi di data uji terhadap baseline kelas mayoritas.
Instagram dan Facebook berbagi definisi model di `src/analysis/profile_tracks_utils.py`; karena datanya kecil
(696 dan 600 akun), keduanya juga melaporkan CV berulang di dalam data latih dan interval bootstrap.

TikTok berbeda: datanya **tidak berlabel**, jadi tidak ada classifier dan tidak ada akurasi. Pipeline
membangun profil perilaku per author (handle diganti kunci pseudonim) dan indikator anomali tanpa
supervisi untuk tinjauan manusia. Dataset ini ada di blok `unlabelled_datasets` di `config.yaml`:
ikut diunduh `scripts/download_datasets.py`, tetapi tidak ikut ingest/process/train (tahap itu butuh label).

## Lapisan penyajian MongoDB
Arsitektur penyajian: **Spark → MongoDB → {dashboard Streamlit, ekspor Power BI}**. MongoDB berjalan di
Docker, kecil (512 MB), dan hanya terbuka di loopback.

```bash
cp .env.example .env          # lalu isi user/password (jangan di-commit)
chmod 600 .env
docker compose -f deploy/mongodb/docker-compose.yml --env-file .env up -d     # nyalakan
docker compose -f deploy/mongodb/docker-compose.yml --env-file .env ps        # status (healthy)
python src/analysis/synthesis.py                                                       # isi koleksi + verifikasi
docker compose -f deploy/mongodb/docker-compose.yml --env-file .env down      # matikan (data tetap)
docker compose -f deploy/mongodb/docker-compose.yml --env-file .env down -v   # matikan + hapus data
```
`synthesis.py` menulis `account_scores` lewat Spark (`mongo-spark-connector` 10.4.0, diunduh dari Maven
saat Spark start; bila gagal otomatis memakai `pymongo`, atau paksa dengan `--no-connector`), lalu
koleksi kecil lain (`model_metrics`, `datasets`, `feature_importance`, `risk_level_definitions`,
`risk_level_summary`, `concept_comparison`, `coordination_evidence`, `high_score_profiles`,
`cross_platform_summary`) dengan `pymongo`, lalu membaca ulang dan mencocokkan hitungannya.
`--skip-mongo` menjalankan analisis + CSV saja. Tabel yang sama diekspor sebagai CSV datar ke
`outputs/powerbi/` untuk Power BI (**Get Data → Text/CSV**); folder itu berisi data per akun sehingga
ada di `.gitignore`.

**Level risiko** 0 (*tidak ada indikasi*), 1 (*indikasi lemah, pantau*), 2 (*indikasi kuat, prioritas
tinjauan manusia*), serta `NA` (*tidak dapat dinilai*, bukan 0). Ambang ditentukan dengan cross-fitting
2 bagian dan hanya diberikan bila model lolos *evidence gate*; level 3–4 (koordinasi/amplifikasi) butuh
data jaringan yang tidak ada di dataset mana pun, sehingga tidak pernah diberikan. Tidak ada aksi otomatis:
level tertinggi berarti antrean tinjauan manusia.

## Dashboard BotRadar (Streamlit, hanya membaca MongoDB)
`streamlit run app/streamlit_app.py` (dari root repo, supaya tema `.streamlit/config.toml` terbaca) membuka
8 halaman dashboard **BotRadar**. **Semua halaman membaca MongoDB saja**; bila MongoDB tidak terjangkau, dashboard menampilkan perintah
untuk menyalakannya lalu berhenti (tidak ada cadangan berupa file).

Navigasi sidebar dikelompokkan: **Sistem** (Arsitektur & Data Lake), **Pipeline per dataset** (Kualitas Data,
EDA, Model & Evaluasi, Streaming; pemilih dataset hanya muncul di sini) dan **Moderasi & sintesis** (Antrean
Review Moderator, Level Risiko, Perbandingan Lintas Platform). Kerangka, banner demo, dan navigasi ada di
`app/streamlit_app.py`; isi setiap halaman di `app/views/`; komponen tampilan dan format angka Indonesia (koma
desimal, titik ribuan) di `app/ui_kit.py`. Tampilannya mengikuti pitch deck kelompok (lihat
[DESIGN.md](DESIGN.md)); font Manrope, logo, favicon, dan ilustrasi vektor deck di-host sendiri di
`app/static/` (font berlisensi OFL; asal ilustrasi di `app/static/illustrations/README.md`), jadi dashboard tidak
memanggil layanan luar.

Judul tab diatur aplikasi, tetapi HTML awal yang dikirim Streamlit (dibaca pratinjau tautan dan mesin pencari
sebelum JavaScript berjalan) tetap berjudul "Streamlit". `python scripts/patch_streamlit_head.py` menulis
`<title>BotRadar</title>`, favicon, dan meta deskripsi ke `index.html` milik Streamlit di venv yang menjalankannya;
skrip ini idempoten, jadi aman dijalankan di setiap start service (mis. `ExecStartPre=`) dan setelah upgrade
Streamlit. `--check` hanya memeriksa.

| Halaman | Koleksi MongoDB | Diisi oleh |
|---|---|---|
| Arsitektur & Data Lake | `pipeline_ingest_manifests`, `pipeline_datasets`, jumlah dokumen tiap koleksi | `run_all.sh` → `src/pipeline/load_mongo.py` |
| Kualitas Data, EDA, Model & Evaluasi | `pipeline_dq`, `pipeline_eda_sample`, `pipeline_feature_stats`, `pipeline_monthly_counts`, `pipeline_metrics`, `pipeline_roc`, `pipeline_feature_importance`, `pipeline_test_predictions` | `src/pipeline/load_mongo.py` |
| Streaming (simulasi) | `stream_scores` | `src/pipeline/stream.py` (setiap micro-batch) |
| Antrean Review Moderator | `account_scores` (filter dataset + level risiko; precision di atas ambang vs base rate bila ada label) | `src/analysis/synthesis.py` |
| Level Risiko | `risk_level_definitions`, `risk_level_summary`, agregasi `account_scores` | `src/analysis/synthesis.py` |
| Perbandingan Lintas Platform | `datasets`, `model_metrics`, `concept_comparison`, `coordination_evidence` | `src/analysis/synthesis.py` |

**Data demo** (`python scripts/seed_demo.py`, butuh database kosong; `--reset` menghapus isi database
`MONGO_DB` dulu) memuat hanya data tanpa identitas akun nyata:
- hasil batch + skor streaming dataset **sintetis** `twitter_bot_detection` yang di-commit di `demo/pipeline/`
  (username buatan Faker) → halaman 1–5 berisi dataset itu saja;
- agregat hasil analisis dari run lengkap (`demo/analysis_aggregates.json`, dibuat
  `scripts/export_demo_snapshot.py` yang menolak menulis bila ada pola identitas) → halaman Level Risiko
  dan Perbandingan Lintas Platform menampilkan angka hasil run lengkap;
- `account_scores` demo = akun uji sintetis, diberi level dengan aturan `synthesis.py`; evidence gate
  gagal (model tanpa sinyal), jadi antrean moderator demo menunjukkan semua akun *Tidak dapat dinilai*.

Yang hanya muncul setelah **run lengkap**: hasil batch dataset nyata (Treiman, Instagram, Facebook),
antrean moderator untuk akun nyata (X, Instagram, Facebook, TikTok) dan skor streaming dataset lain.

Database demo diberi penanda (koleksi `meta`, dokumen `demo_seed`): selama penanda itu ada, **setiap
halaman diawali banner "Mode demo"**, sehingga jumlah baris di halaman Arsitektur terbaca sebagai jumlah
data demo, bukan sistem lengkap. `src/pipeline/load_mongo.py` (langkah terakhir `run_all.sh pipeline`) dan
`src/analysis/synthesis.py` menghapus penanda itu (beserta akun demo di `account_scores`) saat memuat hasil run lengkap.

## Tangkapan layar dashboard
Tangkapan layar di bawah diambil dalam **mode demo** (database diisi `python scripts/seed_demo.py`), **bukan**
dari run lengkap: setiap halaman diawali banner "Mode demo", data per akun hanya berasal dari dataset sintetis
`twitter_bot_detection`, dan halaman Level Risiko serta Perbandingan Lintas Platform memakai agregat hasil
analisis tanpa identitas akun. Diambil dengan Chromium headless, lebar 1440 px, tema terang.

**Antrean Review Moderator** — akun demo sintetis; model gagal *evidence gate*, jadi semuanya *Tidak dapat dinilai*:

![Antrean Review Moderator (mode demo)](docs/img/dashboard/06-antrean-moderator.png)

**Level Risiko** — definisi level 0–4 dan ringkasan per level dari run lengkap (agregat):

![Level Risiko (mode demo)](docs/img/dashboard/07-level-risiko.png)

**Arsitektur & Data Lake**:

![Arsitektur & Data Lake (mode demo)](docs/img/dashboard/01-arsitektur.png)

Halaman lain: [Kualitas Data](docs/img/dashboard/02-kualitas-data.png) ·
[EDA](docs/img/dashboard/03-eda.png) · [Model & Evaluasi](docs/img/dashboard/04-model-evaluasi.png) ·
[Streaming (simulasi)](docs/img/dashboard/05-streaming.png) ·
[Perbandingan Lintas Platform](docs/img/dashboard/08-lintas-platform.png).

## Modul bersama `src/common.py`
Satu modul dipakai kedua jalur (`src/pipeline/` dan `src/analysis/`):
- **konfigurasi & skema**: `load_config`, `path_of`, `landing_path`, `report_dir`, `snake`/`snake_all`
  (`#` di awal nama kolom menjadi `n_`: `#friends` → `n_friends`, sehingga `#tags/post` ≠ `tags/post`),
  `detect_label`, `standardize` (dipakai batch *dan* streaming, jadi fitur training = fitur scoring);
- **Spark**: `get_spark(name, driver_memory="2g", cores=None)`; `cores=None` = semua core (`local[*]`),
  driver 2 GB, 8 shuffle partition, UI mati, zona waktu UTC;
- **helper analisis**: `stratified_split` (80:20 berstrata, seed 42, duplikat tidak hilang),
  `evaluate_binary` (confusion matrix, precision/recall/F1, balanced accuracy, MCC, ROC-AUC, PR-AUC,
  baseline kelas mayoritas), `importance_table`, `save_metrics`, `save_predictions`;
- **MongoDB**: `get_mongo()` (lihat *Environment variables*).

Zona data mengikuti `paths` di `config.yaml`. Pipeline ingest/process/train memakai
`data/bronze|silver|gold/<kunci>`; jalur analisis memakai zona sendiri, **`data/curated/`** dan
**`outputs/`**, sehingga keduanya tidak saling menimpa. Bagian `outputs/` yang berisi data per-akun
(`predictions/`, `powerbi/`, `models/`, `logs/`) ada di `.gitignore`.

## Environment variables
| Variabel | Wajib? | Dipakai oleh | Keterangan |
|---|---|---|---|
| `KAGGLE_USERNAME`, `KAGGLE_KEY` | salah satu cara login Kaggle | `scripts/download_datasets.py` | Alternatif: file `~/.kaggle/kaggle.json` (`chmod 600`), atau token baru di `KAGGLE_API_TOKEN` / `~/.kaggle/access_token`. Tidak perlu bila CSV ditaruh manual di `data/landing/<kunci>/`. |
| `JAVA_HOME` | bila Java 17 bukan `java` default | Spark (semua skrip di `src/`) | Tidak ada path Java yang di-hard-code di kode; mis. `export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64` di Ubuntu. |
| `MONGO_INITDB_ROOT_USERNAME`, `MONGO_INITDB_ROOT_PASSWORD` | ya, untuk MongoDB | `docker-compose.yml`, `common.get_mongo()` | User root MongoDB; compose menolak start bila kosong. |
| `MONGO_PORT` | tidak (default 27017) | compose (port host), `common.get_mongo()` | Ganti bila 27017 sudah dipakai. |
| `MONGO_DB` | tidak (default `socmed_bot_detection`) | `synthesis.py`, `common.get_mongo()` | Nama database. |
| `MONGO_URI` | tidak | `common.get_mongo()` | Hanya bila MongoDB ada di tempat lain (mis. Atlas); tanpa ini URI dirakit dari variabel di atas + `MONGO_HOST`. |

Semua variabel ada di [`.env.example`](.env.example) dengan nilai contoh saja. Salin menjadi `.env`; kode
(`common.load_env()`) dan `docker compose --env-file .env` membacanya, tanpa menimpa variabel yang sudah di-set.
Jangan pernah commit kredensial: `.env`, `.env.*` (kecuali `.env.example`) dan `kaggle.json` sudah ada di `.gitignore`.

## Lint dan test
```bash
pip install -r requirements-dev.txt
ruff check .     # aturan dikunci di pyproject.toml
pytest           # test unit di tests/ (sebagian memakai Spark lokal kecil)
```
CI (GitHub Actions) menjalankan keduanya plus cek format judul PR di setiap pull request.
Alur kerja tim (branch, PR, review, merge) ada di [CONTRIBUTING.md](CONTRIBUTING.md).

## Jumlah data
Jumlah baris per sumber berlabel di zona bronze (sama dengan tabel *Isi data lake* di halaman Arsitektur & Data Lake):

| Dataset | Platform | Baris | Catatan |
|---|---|---:|---|
| `twitter_bot_detection` | X | 50.000 | sintetis (Faker), hanya kontrol negatif |
| `twitter_human_bots` | X | 37.438 | akun nyata, hasil utama |
| `instagram_fake_spammer` | Instagram | 696 | |
| `facebook_spam` | Facebook | 600 | |
| **Total** | | **88.734** | baris berlabel |

TikTok menambah 7.225 video / 6.693 author tanpa label (indikator perilaku, bukan data latih).

## Keterbatasan
- Dataset diproses terpisah per platform; label bot/spam/fake belum tentu sepadan antar-platform.
- `twitter_bot_detection` (50.000 baris) terbukti **sintetis**: kosakata kolom `Tweet` persis 971 kata daftar
  `lorem` Faker, dan model tidak menemukan sinyal (ROC-AUC uji ≈ 0,50; akurasi 0,498 vs baseline 0,500). Dataset
  ini hanya **kontrol negatif**, jangan dilaporkan sebagai akurasi deteksi
  ([ADR 0001](docs/adr/0001-synthetic-x-as-negative-control.md)); dashboard menampilkan peringatan ini otomatis.
- `facebook_spam` berisi 497 profil label 0 dan 103 label 1 (bukan 500/100 seperti kartu Kaggle) yang
  tersusun **dua blok berurutan menurut label**. Akurasi tinggi pada dataset ini terutama mencerminkan
  blok file, bukan perilaku spam; laporkan sebagai kasus peringatan, bukan kemampuan deteksi.
- Streaming memutar ulang akun dari data uji (held-out) lewat file; produksi memakai Kafka.
- Skor model = sinyal bantu untuk review manusia, bukan dasar tunggal untuk menghukum akun.
