# Product

<!-- impeccable:product-schema 1 -->

> Diturunkan dari brief redesign dashboard (Desember 2026) dan isi repo, tanpa sesi wawancara terpisah.
> Butir bertanda *(inferensi)* belum dikonfirmasi langsung oleh kelompok.

## Platform

web

## Users

- **Moderator Trust & Safety** yang memilah akun untuk ditinjau manusia: membuka antrean, memilih level
  risiko, menilai apakah skor lebih baik daripada memilih acak, lalu memeriksa akun teratas.
- **Dosen pengampu dan teman sekelas** mata kuliah Teknologi Big Data (SV IPB) saat presentasi akhir, di
  proyektor dan di laptop. Mereka harus menangkap inti setiap halaman dalam beberapa detik.
- Semua teks antarmuka berbahasa Indonesia.

## Product Purpose

BotRadar adalah sistem Big Data lintas platform untuk mendeteksi akun bot/spam. Spark memproses data
Kaggle (batch dan streaming) dan menulis hasilnya ke MongoDB. Dashboard Streamlit hanya membaca MongoDB
dan menyajikan arsitektur, kualitas data, EDA, evaluasi model, skor streaming, antrean review moderator,
level risiko 0–4, dan perbandingan lintas platform. Berhasil berarti pembaca memahami seberapa kuat setiap
bukti, dan moderator memperoleh urutan peninjauan yang jujur, bukan vonis otomatis.

## Positioning

Hasil diurutkan menurut **bobot bukti**, bukan menurut akurasi. X (Twitter Human-Bots, 37.438 akun nyata)
adalah satu-satunya hasil pada data nyata yang besar. Dataset Facebook adalah artefak dan kasus peringatan.
Dataset Twitter sintetis (Faker) adalah kontrol negatif. Level risiko adalah antrean review, bukan vonis.

## Operating Context

- Live di `streamlit.aldio.dev` sebagai service systemd, terbuka untuk publik (tanpa login); MongoDB dibaca
  sebagai user read-only.
- Mode demo (`scripts/seed_demo.py`) mengisi MongoDB dengan data sintetis dan agregat tanpa identitas akun.
  Tangkapan layar yang masuk repo selalu diambil dari mode demo.
- Dashboard dan pitch deck Figma kelompok harus terbaca sebagai satu produk.

## Capabilities and Constraints

- Dashboard hanya membaca MongoDB; tidak ada cadangan berupa file, dan tidak ada panggilan jaringan eksternal
  saat runtime (font di-host sendiri).
- NA (tidak dapat dinilai) bukan Level 0. Level 3–4 tidak dapat dicapai dengan data yang ada.
- Model yang gagal *evidence gate* membuat semua akunnya berstatus NA.
- Tidak ada username atau ID akun nyata di apa pun yang di-commit.
- Streamlit 1.67, Plotly, pandas; CI menjalankan ruff dan pytest (AppTest terhadap MongoDB sekali pakai).

## Brand Commitments

- Nama produk **BotRadar** (karya Kelompok 4); sistem desain mengikuti pitch deck Figma kelompok: font Manrope, warna
  utama `#1E5BD8`, kartu KPI, bilah insight, warna level risiko yang sama di setiap grafik dan badge.
- Wordmark, mark perisai-radar, favicon, dan sistem ilustrasi vektor BotRadar berasal dari deck yang sama
  (`klp4-ui-ref/botradar_svg/`, di luar repo); salinannya ada di `app/static/`.
- Format angka Indonesia: koma desimal, titik ribuan.

## Evidence on Hand

- Data demo dan agregat di repo (`demo/analysis_aggregates.json`, keluaran pipeline sintetis di `demo/pipeline/`).
- Referensi visual deck: `klp4-ui-ref/04.png`, `09.png`, `12.png`, `14.png` (di luar repo).
- Tidak ada testimoni, pengguna, atau klaim kinerja selain angka yang dihitung pipeline.

## Product Principles

1. Bobot bukti lebih dulu daripada angka yang mengesankan.
2. Skor adalah sinyal bantu untuk tinjauan manusia, bukan dasar tunggal untuk menghukum akun.
3. Peringatan dan keterbatasan selalu terlihat di samping angka yang dibatasinya.
4. Setiap halaman terbaca dalam beberapa detik di proyektor *(inferensi dari skenario presentasi)*.

## Accessibility & Inclusion

Kontras teks minimal WCAG AA. Level risiko tidak pernah dibedakan oleh warna saja: nomor dan nama level selalu
ikut tampil.
