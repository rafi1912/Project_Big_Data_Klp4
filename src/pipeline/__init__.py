"""Jalur operasional (pipeline Rafi), dijalankan per tahap dari config.yaml:
ingest -> process -> train -> load_mongo, plus streaming (simulate_feed -> stream).

Setiap modul bisa dijalankan dari root repo, mis. `python src/pipeline/ingest.py`.
"""
