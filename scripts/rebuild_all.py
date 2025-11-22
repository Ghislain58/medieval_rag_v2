#!/usr/bin/env python
"""
Script utilitaire pour reconstruire tout le pipeline RAG :

  1) Corpus JSONL (chunks + entités)
  2) Index FAISS (embeddings E5-large)

Usage :

  source venv/bin/activate
  python scripts/rebuild_all.py

Options :

  --skip-corpus  : ne reconstruit que FAISS
  --skip-index   : ne reconstruit que le corpus
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"


def run_step(label: str, script_name: str) -> None:
    """
    Exécute un script Python du dossier scripts/ avec log + timing.
    """
    script_path = SCRIPTS_DIR / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Script introuvable : {script_path}")

    cmd = [sys.executable, str(script_path)]

    print("\n======================================")
    print(f"  🧱 {label}")
    print("======================================")
    print(f"$ {' '.join(cmd)}")
    t0 = time.perf_counter()

    # check=True → lève une exception si le script échoue
    subprocess.run(cmd, check=True)

    dt = time.perf_counter() - t0
    print(f"✅ Terminé en {dt:.1f} secondes.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reconstruit le corpus JSONL et l'index FAISS."
    )
    parser.add_argument(
        "--skip-corpus",
        action="store_true",
        help="Ne pas reconstruire le corpus (corpus_chunks.jsonl).",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Ne pas reconstruire l'index FAISS.",
    )

    args = parser.parse_args()

    if args.skip_corpus and args.skip_index:
        print("⚠️  Rien à faire : --skip-corpus et --skip-index sont tous les deux activés.")
        sys.exit(0)

    print("🚀 Reconstruction complète du pipeline RAG")
    print(f"   Racine projet : {ROOT}")
    print()

    # 1) Corpus JSONL
    if not args.skip_corpus:
        run_step(
            "Étape 1/2 — Reconstruction du corpus (chunks + entités)",
            "build_corpus_jsonl.py",
        )
    else:
        print("⏭  Étape 1/2 — Corpus ignoré (--skip-corpus).")

    # 2) Index FAISS
    if not args.skip_index:
        run_step(
            "Étape 2/2 — Construction de l'index FAISS (embeddings)",
            "build_faiss_index.py",
        )
    else:
        print("⏭  Étape 2/2 — Index FAISS ignoré (--skip-index).")

    print("\n\n🎉 Reconstruction complète terminée. Le pipeline est prêt à être utilisé.")


if __name__ == "__main__":
    main()
