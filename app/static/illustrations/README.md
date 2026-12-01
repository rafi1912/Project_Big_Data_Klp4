# Ilustrasi BotRadar

Sumber: sistem ilustrasi vektor pitch deck BotRadar (file Figma Kelompok 4), diekspor sebagai SVG. File di sini
adalah salinan apa adanya, kecuali `radar-corner.svg`: potongan pojok kanan atas dari `bg-radar-rings.svg` deck,
hanya `width`/`height`/`viewBox` elemen `<svg>` yang diubah (`viewBox="1500 0 420 420"`); path-nya tidak berubah.

Semua SVG berupa path vektor: tanpa teks, gambar raster, skrip, atau URL luar (dicek `tests/test_ui_kit.py`).
Dipakai sebagai `<img alt="" aria-hidden="true">` lewat `ui_kit.illustration()`; dekoratif, tidak pernah membawa
informasi yang tidak ada di teks.

| File | Dipakai di |
|---|---|
| `hero-network.svg` | pita pembuka halaman Arsitektur (beranda) |
| `spot-data-stack.svg` | header Kualitas Data |
| `spot-goal-features.svg` | header EDA |
| `spot-goal-classification.svg` | header Model & Evaluasi; peran "Hasil utama" di daftar bobot bukti |
| `spot-timeline.svg` | header Streaming |
| `icon-method-null-handling.svg` | peran "Tanpa label · indikator saja" (TikTok) di daftar bobot bukti |
| `spot-human-in-loop.svg` | header Antrean Review Moderator |
| `scene-review-queue.svg` | header Level Risiko |
| `spot-platforms.svg` | header Perbandingan Lintas Platform |
| `spot-file-blocks.svg` | peran "Artefak · kasus peringatan" (Facebook) |
| `spot-dice.svg` | peran "Kontrol negatif" (X sintetis) dan data demo |
| `spot-small-audience.svg` | peran "Sampel kecil pendukung" (Instagram) |
| `spot-goal-pipeline.svg` | keadaan kosong (belum ada data) dan MongoDB tidak terjangkau (abu-abu) |
| `radar-corner.svg` | dekorasi kaki sidebar (layar tinggi saja) |

`../favicon.png` (64 px) dan `../apple-touch-icon.png` (180 px) dirender dari `../favicon.svg` dengan Chromium
headless; tidak ada raster lain yang dibuat.
