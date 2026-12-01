#!/usr/bin/env bash
# Menjalankan pipeline batch end-to-end untuk semua dataset yang ada di data/landing/<kunci>/
set -euo pipefail
cd "$(dirname "$0")"
python src/pipeline/ingest.py     # 1. landing  -> bronze
python src/pipeline/process.py    # 2. bronze   -> silver + gold + laporan kualitas data
python src/pipeline/train.py      # 3. silver   -> model terbaik + metrik
python src/pipeline/load_mongo.py || echo "[run_all] PERINGATAN: hasil batch ada di disk tetapi BELUM dimuat ke MongoDB (dashboard hanya membaca MongoDB). Nyalakan MongoDB lalu: python src/pipeline/load_mongo.py"   # 4. hasil -> MongoDB
echo
echo "Batch selesai. Streaming demo (contoh dataset twitter_bot_detection):"
echo "  python src/pipeline/simulate_feed.py twitter_bot_detection --reset --batches 5 --size 200 --interval 3 &"
echo "  python src/pipeline/stream.py twitter_bot_detection"
echo "Dashboard (membaca MongoDB):  streamlit run app/streamlit_app.py"
