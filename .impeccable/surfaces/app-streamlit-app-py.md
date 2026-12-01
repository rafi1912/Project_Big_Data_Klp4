---
version: 1
slug: "app-streamlit-app-py"
primary_target: "app/streamlit_app.py"
related_targets: ["app/views"]
---

# Surface: dashboard Streamlit BotRadar

Scope: semua 8 halaman `app/streamlit_app.py` + `app/views/*`. Mode: **Operate**. Pengunjung: moderator Trust & Safety (triase) dan dosen/kelas saat presentasi (proyektor + laptop). Tugas: membaca bobot bukti dan antrean review dalam beberapa detik. Batasan: hanya MongoDB, tanpa jaringan eksternal saat runtime, tanpa identitas akun nyata di repo, AA.

## Direction contract

THESIS: Dashboard ini adalah pitch deck yang bisa dioperasikan: setiap halaman membuka dengan klaim satu kalimat dan bukti di bawahnya. Menolak susunan default Streamlit (judul besar, tembok `st.info`, tabel snake_case).

OWN-WORLD: Dipin dari deck Figma kelompok. Latar putih, tinta `#16181D`, biru `#1E5BD8` hanya untuk aksi, frasa kunci, dan seri utama; panel `#EEF3FD`; garis `#D9DCE2`/`#F1F3F6`; Manrope di semua teks; warna level risiko L0–L4/NA dari slide 12, selalu bersama nomor dan nama level.

STORY: Pengunjung tahu halaman apa ini (chip grup + judul berfrasa biru), angka apa yang penting (kartu KPI), seberapa jauh angka itu boleh dipercaya (badge vonis dan callout), lalu detail (grafik bertema sama, tabel berlabel manusia).

FIRST VIEWPORT: Sidebar: logo BotRadar, navigasi tiga grup bermaterial-ikon, pemilih dataset (hanya halaman pipeline). Utama: banner mode demo tipis; di beranda saja pita pembuka biru BotRadar (wordmark putih, satu kalimat, ilustrasi jaringan; ilustrasi hilang di bawah 640px); lalu chip, judul h1 dengan satu frasa biru dan ubin ilustrasi halaman di kanan (hilang di bawah 640px), garis biru, subjudul satu baris, baris kartu KPI, lalu callout vonis.

FORM: Pinned world (deck Figma, rebrand BotRadar), bukan hasil undian; seed: none (pinned by brief: deck Figma). Gerak: transisi bawaan Streamlit, plus satu riak cincin di pita beranda (dua kali saat dibuka, lalu diam; mati bila prefers-reduced-motion).

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
