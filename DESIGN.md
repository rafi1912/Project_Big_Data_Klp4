---
name: BotRadar
description: Dashboard Streamlit deteksi akun bot/spam lintas platform, dibaca seperti pitch deck Figma kelompok yang bisa dioperasikan.
colors:
  primary: "#1E5BD8"
  chart-blue-soft: "#8EADF0"
  ink: "#16181D"
  muted: "#5C6066"
  slate-neutral: "#A9AFBA"
  border: "#D9DCE2"
  hairline: "#F1F3F6"
  table-rule: "#E6E8EC"
  panel-blue: "#EEF3FD"
  sidebar-wash: "#F6F8FC"
  paper: "#FFFFFF"
  selection-blue: "#CBD9F7"
  success: "#17602B"
  success-bg: "#E8F3EA"
  danger: "#B42318"
  danger-bg: "#FDECEA"
  caution-text: "#7A4D00"
  caution-bg: "#FDF3DC"
  orange-text: "#8F3F0A"
  orange-bg: "#FCEADF"
  level-0: "#2E9E5B"
  level-1: "#E9B949"
  level-2: "#E8772E"
  level-3: "#EDABAB"
  level-4: "#D29999"
  level-na: "#A9AFBA"
typography:
  display:
    fontFamily: "Manrope, sans-serif"
    fontSize: "2.25rem"
    fontWeight: 700
  headline:
    fontFamily: "Manrope, sans-serif"
    fontSize: "1.25rem"
    fontWeight: 700
  title:
    fontFamily: "Manrope, sans-serif"
    fontSize: "1.125rem"
    fontWeight: 700
  kpi-value:
    fontFamily: "Manrope, sans-serif"
    fontSize: "2rem"
    fontWeight: 800
    lineHeight: 1.1
    letterSpacing: "-0.02em"
    fontFeature: "\"tnum\""
  subtitle:
    fontFamily: "Manrope, sans-serif"
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.55
  body:
    fontFamily: "Manrope, sans-serif"
    fontSize: "1rem"
    fontWeight: 400
  body-sm:
    fontFamily: "Manrope, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "Manrope, sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 600
    lineHeight: 1.4
  label-caps:
    fontFamily: "Manrope, sans-serif"
    fontSize: "0.75rem"
    fontWeight: 600
    letterSpacing: "0.04em"
rounded:
  xs: "4px"
  sm: "8px"
  base: "10px"
  md: "12px"
  pill: "999px"
spacing:
  page-top: "1.5rem"
  xs: "0.25rem"
  sm: "0.5rem"
  md: "0.75rem"
  kpi-gap: "0.875rem"
  lg: "1rem"
components:
  kpi-card:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.primary}"
    typography: "{typography.kpi-value}"
    rounded: "{rounded.md}"
    padding: "1rem 1.125rem 1.05rem"
  kpi-card-accent:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.primary}"
    rounded: "{rounded.md}"
    padding: "1rem 1.125rem 1.05rem"
  kpi-card-muted:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.md}"
    padding: "1rem 1.125rem 1.05rem"
  kpi-icon-tile:
    backgroundColor: "{colors.panel-blue}"
    textColor: "{colors.primary}"
    rounded: "{rounded.sm}"
    size: "2.25rem"
  source-pill:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.muted}"
    typography: "{typography.label-caps}"
    rounded: "{rounded.pill}"
    padding: "0.2rem 0.75rem"
  badge-primary:
    backgroundColor: "{colors.panel-blue}"
    textColor: "{colors.primary}"
    typography: "{typography.label}"
    rounded: "{rounded.pill}"
    padding: "0.15rem 0.6rem"
  badge-caution-artefact:
    backgroundColor: "{colors.danger-bg}"
    textColor: "{colors.danger}"
    typography: "{typography.label}"
    rounded: "{rounded.pill}"
    padding: "0.15rem 0.6rem"
  badge-neutral:
    backgroundColor: "{colors.hairline}"
    textColor: "{colors.muted}"
    typography: "{typography.label}"
    rounded: "{rounded.pill}"
    padding: "0.15rem 0.6rem"
  level-square:
    textColor: "{colors.ink}"
    rounded: "{rounded.sm}"
    size: "2.25rem"
  rank-disc:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.paper}"
    rounded: "{rounded.pill}"
    size: "1.75rem"
  rank-disc-dim:
    backgroundColor: "{colors.slate-neutral}"
    textColor: "{colors.ink}"
    rounded: "{rounded.pill}"
    size: "1.75rem"
  list-row-focus:
    backgroundColor: "{colors.panel-blue}"
    textColor: "{colors.ink}"
    padding: "0.9rem 1.1rem"
  chart-header-bar:
    backgroundColor: "{colors.panel-blue}"
    textColor: "{colors.primary}"
    rounded: "{rounded.sm}"
    padding: "0.5rem 0.875rem"
  callout-insight:
    backgroundColor: "{colors.panel-blue}"
    textColor: "{colors.ink}"
    rounded: "{rounded.base}"
---

# Design System: BotRadar

## Overview

**Creative North Star: "Pitch Deck yang Bisa Dioperasikan"**

Dunia visual dashboard ini dipin dari pitch deck Figma kelompok: kertas putih, tinta hampir hitam, satu biru kerja, Manrope di semua teks. Setiap halaman dibaca seperti satu slide: judul berisi satu frasa biru, garis biru tipis, satu kalimat klaim, baris kartu KPI, lalu bukti (callout vonis, grafik bertema sama, tabel berlabel manusia). Kepadatan sedang: cukup lega untuk proyektor, cukup rapat untuk moderator yang memindai antrean.

Warna dipakai sebagai arti, bukan hiasan. Biru berarti "angka ini boleh dipercaya" atau "ini frasa kuncinya"; tinta berarti "lihat, tapi jangan dikutip sebagai kemampuan"; merah berarti artefak atau gagal; warna level risiko hanya muncul berdampingan dengan nomor dan nama levelnya. Sistem ini datar: kedalaman datang dari garis 1px, panel biru muda, dan baris redup, tidak ada bayangan.

Semua angka berformat Indonesia (koma desimal, titik ribuan, tanda minus tipografis U+2212) dan memakai angka tabular di KPI dan tabel. Teks antarmuka berbahasa Indonesia.

**Key Characteristics:**
- Putih + tinta `ink` + satu biru `primary`; panel `panel-blue` untuk bidang informasi.
- Manrope variabel (200–800) di-host sendiri; tidak ada font lain kecuali mono bawaan Streamlit untuk `kode`.
- Datar: garis `border`/`hairline`, tanpa bayangan.
- Biru = hasil tepercaya; tinta = hasil yang dibatasi; merah = artefak/kegagalan.
- Tangga level risiko L0–L4/NA dengan warna dari slide 12 deck, teks selalu tinta.
- Identitas BotRadar: wordmark + mark perisai-radar, ilustrasi spot vektor deck sebagai penunjuk halaman, pita pembuka biru hanya di beranda.

## Colors

Palet netral-dingin dengan satu biru kerja dan satu tangga warna semantik untuk level risiko.

### Primary
- **Biru Deck** (`primary`): frasa kunci di judul h1 (`:blue[…]`), garis bawah judul, nilai KPI yang tepercaya, bingkai kartu KPI aksen, chip/badge "Hasil utama", cakram peringkat, judul bilah grafik, seri pertama setiap grafik, link, tombol dan slider bawaan Streamlit. Putih di atasnya 5,9:1.
- **Biru Lembut Grafik** (`chart-blue-soft`): seri kedua grafik dan titik mark logo. Tidak pernah dipakai untuk teks.

### Neutral
- **Tinta** (`ink`): semua teks utama, nilai KPI yang dibatasi, teks di atas warna level.
- **Abu Redaksi** (`muted`): subjudul, keterangan, meta baris, label sumbu dan legenda, header tabel, teks baris redup (6,3:1 di putih, 5,7:1 di `hairline`).
- **Batu** (`slate-neutral`): seri ketiga/pembanding grafik, cakram peringkat redup, level NA.
- **Garis** (`border`): bingkai kartu KPI, daftar, pill sumber, garis sumbu grafik, garis widget.
- **Garis Rambut** (`hairline`): pemisah baris daftar, grid grafik, latar `kode` sebaris, latar baris tabel redup, latar badge netral; juga `secondaryBackgroundColor` tema.
- **Garis Tabel** (`table-rule`): garis sel dataframe saja.
- **Panel Biru** (`panel-blue`): callout insight, bilah judul grafik, ubin ikon KPI, baris fokus di daftar, latar badge biru.
- **Sapuan Sidebar** (`sidebar-wash`): latar sidebar dan header dataframe.
- **Kertas** (`paper`): latar halaman, kartu, grafik.
- **Seleksi** (`selection-blue`): sorotan teks terpilih.

### Semantik
- **Merah Artefak** (`danger` di atas `danger-bg`): callout error/vonis LEMAH, badge "Artefak · kasus peringatan", sel peran Facebook, keterangan KPI yang turun (5,75:1).
- **Hijau Lolos** (`success` di atas `success-bg`): callout vonis WAJAR, keterangan KPI yang naik.
- **Kuning Waspada** (`caution-text` di atas `caution-bg`): callout waspada/peringatan, badge "Kontrol negatif"/"Demo sintetis", sel bukti "sebagian".
- **Oranye** (`orange-text` di atas `orange-bg`): pasangan palet tema Streamlit; tersedia, belum dipakai komponen khusus.

### Tangga Level Risiko
`level-0` hijau, `level-1` kuning, `level-2` oranye, `level-3` merah muda, `level-4` merah muda gelap, `level-na` batu. Teks di atas semuanya `ink` (kontras terendah 5,2:1 di L0).

### Named Rules
**The Blue Means Trusted Rule.** Nilai KPI biru hanya untuk hasil yang boleh dikutip. Di bawah vonis LEMAH/WASPADA, evidence gate yang gagal, atau sampel kecil/kontrol negatif, kartu memakai nada tinta (`muted` tone). Satu kartu aksen (bingkai biru 1,5px) per baris, untuk angka yang dikutip.

**The Never Color Alone Rule.** Warna level tidak pernah tampil tanpa nomor dan nama level (`2 · Indikasi kuat …`); peran dataset tidak pernah tampil tanpa labelnya. Teks di atas warna level selalu `ink`, tidak pernah putih (putih di L0 hanya 3,4:1).

**The Artefact Stays Red Rule.** Dataset berperan `cautionary_artefact` (Facebook) selalu memakai badge merah, baris redup (`hairline` + `muted`), dan cakram peringkat batu, sementara sel peran merahnya tetap berwarna. Akurasinya tidak pernah tampil biru.

## Typography

**Display Font:** Manrope (variabel 200–800, self-hosted `app/static`, dengan fallback sans-serif)
**Body Font:** Manrope
**Label/Mono Font:** mono bawaan Streamlit, hanya untuk `kode` sebaris (nama koleksi, perintah)

**Character:** Satu grotesk geometris yang sama dengan deck; hierarki dibangun dari bobot (400 → 800) dan warna, bukan dari pergantian keluarga.

### Hierarchy
- **Display** (700, 2.25rem): judul halaman h1 (`st.title`), satu frasa dibungkus biru. Satu per halaman.
- **Headline** (700, 1.25rem): subjudul seksi (`st.subheader`), mis. "Tangga level risiko".
- **Title** (700, 1.125rem): h3; jarang.
- **KPI Value** (800, 2rem, 1.1, -0.02em, angka tabular): nilai kartu KPI; turun ke 1.6rem di bawah 640px.
- **Subtitle** (400, 1rem, 1.55, maks 75ch, `muted`, frasa tebal `ink` 700): satu kalimat klaim di bawah garis biru.
- **Body** (400, 1rem): paragraf, callout, sel tabel.
- **Body Small** (400, 0.875rem, 1.5): meta baris daftar, fakta, kutipan verdict.
- **Label** (600, 0.8125rem, 1.4): badge, keterangan KPI, cakram peringkat; label KPI 700 0.9375rem `ink`.
- **Label Caps** (600, 0.75rem, 0.04em, huruf besar): hanya pill sumber "MONGODB · koleksi"; nama koleksinya tetap huruf asli.

### Named Rules
**The Indonesian Numerals Rule.** Setiap angka melewati formatter `fmt_*`: `37.438`, `0,854`, `85,4%`, `−0,003`. Plotly memakai `separators=",."`. Tidak ada angka mentah pandas di layar.

**The One Blue Phrase Rule.** Judul h1 membawa tepat satu frasa biru; callout boleh menebalkan satu frasa biru kunci.

## Layout

Layout `wide` Streamlit dengan padding atas 1.5rem dan sidebar `sidebar-wash`. Sidebar: logo, navigasi tiga grup (Sistem / Pipeline per dataset / Moderasi & sintesis) dengan ikon Material, pemilih dataset hanya di halaman pipeline, lalu keterangan sumber MongoDB.

Urutan halaman tetap: banner mode demo (bila ada) → kepala halaman (pill sumber di kanan) → h1 → garis biru 2px + subjudul → baris KPI → callout vonis/peringatan → grafik dua kolom (`gap="large"`) → tabel. KPI memakai grid `auto-fit, minmax(10.5rem, 1fr)` dengan celah 0.875rem: empat sejajar di 1440px, dua per baris di 390px. Di bawah 640px baris daftar membungkus dan sisi kanan (badge) turun ke baris sendiri dengan inden 3.25rem; kepala halaman membungkus dan pill sumber turun.

## Elevation & Depth

Datar sepenuhnya. Tidak ada `box-shadow` di CSS khusus. Satu-satunya lapisan bertumpuk adalah pita pembuka beranda (ilustrasi di lingkaran putih di atas lingkaran putih 10%), sama dengan sampul deck. Kedalaman dinyatakan dengan garis 1px `border`, pemisah `hairline`, bidang `panel-blue` untuk informasi yang disorot, dan peredupan (`hairline` + `muted`) untuk yang tidak boleh dikutip.

### Named Rules
**The Flat Deck Rule.** Permukaan tidak pernah terangkat. Penekanan = bingkai biru 1,5px atau panel biru, bukan bayangan.

## Shapes

Sudut lembut bertingkat: 4px untuk `kode` sebaris, 8px untuk ubin kecil (ikon KPI, kotak level, bilah judul grafik), 10px untuk widget/callout/tabel Streamlit (`baseRadius`), 12px untuk kartu KPI dan daftar, pill penuh untuk chip, badge, pill sumber, dan cakram peringkat. Garis 1px standar; 1,5px untuk penekanan biru; 2px hanya untuk garis di bawah judul.

## Components

### Kepala Halaman
Satu kalimat klaim yang dipimpin judul. Baris atas: chip seksi di kiri (pill bergaris `primary` 1,5px, teks `primary` 600 0.875rem) berisi `grup · topik` sesuai navigasi, mis. `Pipeline · Model`, `Risiko · Level`. Chip ini pola deck yang dipin brief kelompok dan dipakai sebagai penunjuk arah, bukan hiasan. Di sebelahnya badge peran dataset bila relevan, dan pill sumber (`label-caps`, garis `border`, ikon database, `MONGODB · koleksi`) rata kanan. Lalu h1 dengan satu frasa biru, garis atas biru 2px dengan padding 0.75rem, dan subjudul `muted`.
Di kanan chip dan judul ada ubin ilustrasi halaman (`art=`): panel `panel-blue` rasio 3:2, radius 14px, lebar
maksimum 10.5rem, berisi satu ilustrasi spot deck. Ubin ini membantu orientasi (setiap halaman punya gambarnya
sendiri) dan disembunyikan di bawah 640px supaya judul tetap di layar pertama.

### Pita Pembuka (beranda)
Hanya di halaman Arsitektur. Bidang `primary` radius 16px: wordmark putih, satu kalimat BotRadar 1.375rem/700
putih, dan `hero-network` di lingkaran `panel-blue` bergaris putih 6px. Dua cincin putih beriak dua kali saat
halaman dibuka (6 detik, ease-out) lalu diam; tidak beriak sama sekali bila `prefers-reduced-motion: reduce`. Tidak
ada pill atau elemen yang tampak bisa diklik. Di bawah 640px ilustrasi disembunyikan supaya judul halaman masuk
layar pertama.

### Ilustrasi
Aset vektor deck di `app/static/illustrations/` (lihat README di sana), selalu `<img alt="" aria-hidden="true">`
lewat `ui.illustration()`: dekoratif, tidak pernah membawa informasi yang tidak ada di teks, tidak pernah di
bawah teks atau tabel. Pemetaan tetap: Kualitas Data `spot-data-stack`, EDA `spot-goal-features`, Model
`spot-goal-classification`, Streaming `spot-timeline`, Antrean `spot-human-in-loop`, Level Risiko
`scene-review-queue`, Lintas Platform `spot-platforms`. Peran dataset di daftar bobot bukti memakai ubin 3:2
kecil 3.5rem (`ui.ROLE_ART`): artefak `spot-file-blocks`, kontrol negatif `spot-dice`, tanpa label
`icon-method-null-handling`, sampel kecil `spot-small-audience`, hasil utama `spot-goal-classification`. Keadaan
kosong memakai `spot-goal-pipeline` (ubin 9rem, rata kiri dengan pesannya) di atas pesannya; MongoDB tidak
terjangkau memakai versi abu-abu. Cincin radar deck
(`radar-corner`) hanya menghiasi kaki sidebar, dan hanya bila layar cukup tinggi.

### Kartu KPI
Ringkas dan jujur. Kartu putih, garis `border` 1px, radius 12px, padding 1rem 1.125rem; ubin ikon Material 2.25rem di `panel-blue`; nilai `kpi-value`; label 700 `ink`; keterangan `muted` 0.8125rem.
- **Nada default:** nilai biru.
- **Aksen:** bingkai biru 1,5px; satu per baris, untuk angka yang dikutip.
- **Muted:** nilai `ink`; wajib di bawah LEMAH/WASPADA, gate gagal, sampel kecil, atau angka pembanding (base rate, duplikat dibuang).
- **Keterangan naik/turun:** `success`/`danger` 600, hanya untuk selisih bertanda.

### Badge
Pill 0.8125rem/600, padding 0.15rem 0.6rem, teks warna di atas latar pasangannya: biru "Hasil utama", merah "Artefak · kasus peringatan", kuning "Kontrol negatif"/"Demo sintetis", abu "Sampel kecil pendukung"/"Tanpa label"/"belum dapat dicapai". Di sidebar memakai badge markdown bawaan Streamlit dengan palet tema yang sama.

### Callout
Alert bawaan Streamlit yang diwarnai tema, selalu dengan ikon Material: insight (biru, teks diubah ke `ink`, ikon lampu), peringatan (kuning), error (merah), sukses (hijau). Vonis `train.py` dipetakan: LEMAH → error, WASPADA → warning, lainnya → success; teks vonis tidak diubah.

### Daftar Bertingkat (tangga level, urutan bobot bukti)
Daftar bergaris `border`, radius 12px, baris dipisah `hairline`, padding 0.9rem 1.1rem. Kiri: kotak level 2.25rem (warna level, angka 800 `ink`) atau cakram peringkat 1.75rem (biru/putih; batu/tinta bila redup). Tengah: judul 700, meta `body-sm` `muted` dengan nilai tebal `ink`. Kanan: badge. Baris fokus memakai `panel-blue`; baris tidak tercapai atau artefak memakai judul `muted`.

### Bilah Judul Grafik
Judul grafik digambar di luar Plotly: panel `panel-blue` radius 8px, judul biru 700 0.9375rem, subjudul `muted` 0.8125rem sebaris. Grafik di bawahnya memakai satu template Plotly: Manrope 13px `ink`, latar putih, grid `hairline`, sumbu `border`, tick `muted` 12px, legenda horizontal kiri, colorway `primary` → `chart-blue-soft` → `slate-neutral` → `muted` → kuning L1, hoverlabel putih bergaris `border`. Grafik level memakai warna level, dengan nama level di legenda.

### Tabel
`st.dataframe` lewat `ui.table`: label kolom bahasa Indonesia, angka rata kanan dan berformat Indonesia, header `sidebar-wash` dengan teks `muted`, garis `table-rule`. Sel level berwarna level + `ink` 600 + label `nomor · nama`. Baris redup: `hairline` + `muted`; sel bermakna (level, peran) tetap berwarna.

### Navigasi
`st.navigation` berkelompok dengan ikon Material; halaman aktif memakai sorotan bawaan tema (latar biru muda, teks tebal). Di atasnya wordmark BotRadar (`st.logo`), dan saat sidebar diciutkan hanya mark perisai-radar. Di mobile sidebar runtuh ke tombol mark. Judul tab: `Halaman · BotRadar`; HTML awal Streamlit diberi `<title>BotRadar</title>` dan meta deskripsi oleh `scripts/patch_streamlit_head.py`.

## Do's and Don'ts

### Do:
- **Do** memakai `ui.page_header`, `ui.kpi_row`, `ui.chart`, dan `ui.table` untuk setiap halaman baru, supaya urutan judul → klaim → KPI → bukti tetap sama.
- **Do** menurunkan nada KPI ke `muted` (tinta) setiap kali hasilnya dibatasi vonis LEMAH/WASPADA atau evidence gate gagal, dan untuk angka pembanding atau dataset pendukung di samping hasil utama.
- **Do** menampilkan warna level hanya bersama `level_label()` (`nomor · nama`), dengan teks `ink`.
- **Do** memperlakukan Facebook (`cautionary_artefact`) dengan badge merah, baris redup, dan cakram peringkat batu di setiap tabel/daftar.
- **Do** memformat setiap angka dengan `fmt_*` (koma desimal, titik ribuan, minus U+2212) dan angka tabular.
- **Do** memakai ikon Material (font bawaan Streamlit) di KPI, callout, dan navigasi; tanpa jaringan eksternal.

### Don't:
- **Don't** mewarnai biru angka yang tidak boleh dikutip sebagai kemampuan deteksi.
- **Don't** menaruh teks putih di atas warna level risiko, atau menampilkan warna level tanpa nomor dan nama.
- **Don't** menambah bayangan, gradien, atau animasi masuk. Gerak sendiri hanya riak cincin di pita beranda (dua kali saat dibuka, lalu diam), dan tidak ada sama sekali bila pengguna memilih gerak dikurangi.
- **Don't** menaruh ilustrasi di belakang teks, angka, atau tabel, atau memakai ilustrasi sebagai satu-satunya pembawa arti; setiap ilustrasi dekoratif dan `aria-hidden`.
- **Don't** memuat font dari Google Fonts atau CDN; Manrope di-host sendiri.
- **Don't** menampilkan nama kolom snake_case atau angka berformat Inggris.
- **Don't** mengisi chip seksi dengan teks dekoratif atau mengulang judul (chip hanya berisi `grup · topik`), dan jangan menambah label lain di atas judul.
