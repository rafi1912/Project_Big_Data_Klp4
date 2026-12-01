#!/usr/bin/env bash
# Satu runner untuk kedua jalur (lihat README, "Struktur kode"). Semua perintah berjalan dari root repo.
#   bash run_all.sh            # = pipeline
#   bash run_all.sh pipeline   # jalur operasional, semua dataset di data/landing/<kunci>/: ingest -> process -> train -> MongoDB
#   bash run_all.sh analysis   # jalur analisis: twitter -> instagram -> facebook -> tiktok -> synthesis
#   bash run_all.sh all        # pipeline lalu analysis
set -euo pipefail
cd "$(dirname "$0")"

usage() {
  echo "Pemakaian: bash run_all.sh [pipeline|analysis|all]   (default: pipeline)"
  echo "  pipeline  src/pipeline/: ingest -> process -> train -> load_mongo"
  echo "  analysis  src/analysis/: twitter -> instagram -> facebook -> tiktok -> synthesis"
  echo "  all       pipeline lalu analysis"
}

run_pipeline() {
  python src/pipeline/ingest.py     # 1. landing  -> bronze
  python src/pipeline/process.py    # 2. bronze   -> silver + gold + laporan kualitas data
  python src/pipeline/train.py      # 3. silver   -> model terbaik + metrik
  python src/pipeline/load_mongo.py || echo "[run_all] PERINGATAN: hasil batch ada di disk tetapi BELUM dimuat ke MongoDB (dashboard hanya membaca MongoDB). Nyalakan MongoDB lalu: python src/pipeline/load_mongo.py"   # 4. hasil -> MongoDB
  echo
  echo "Batch selesai. Streaming demo (contoh dataset twitter_bot_detection):"
  echo "  python src/pipeline/simulate_feed.py twitter_bot_detection --reset --batches 5 --size 200 --interval 3 &"
  echo "  python src/pipeline/stream.py twitter_bot_detection"
  echo "Dashboard (membaca MongoDB):  streamlit run app/streamlit_app.py"
}

run_analysis() {
  python src/analysis/twitter_pipeline.py     # twitter_real + twitter_synthetic
  python src/analysis/instagram_pipeline.py
  python src/analysis/facebook_pipeline.py
  python src/analysis/tiktok_pipeline.py      # SETELAH track lain: membaca metriknya
  python src/analysis/synthesis.py            # level risiko 0-4, lintas platform, MongoDB + CSV Power BI
}

case "${1:-pipeline}" in
  pipeline)  run_pipeline ;;
  analysis)  run_analysis ;;
  all)       run_pipeline; echo; run_analysis ;;
  -h|--help) usage ;;
  *)         usage >&2; exit 2 ;;
esac
