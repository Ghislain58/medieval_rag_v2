from pathlib import Path

# Racine du projet (2 niveaux au-dessus de ce fichier)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# DATA
DATA_DIR = PROJECT_ROOT / "data"
SOURCES_DIR = DATA_DIR / "sources"
CHUNKS_DIR = DATA_DIR / "chunks"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"

# LEXIQUES
LEXICON_DIR = PROJECT_ROOT / "mes_documents_historiques"
LEXICON_V2 = LEXICON_DIR / "entity_lexicon_v2_clean.json"
LEXICON_V3 = LEXICON_DIR / "entity_lexicon_v3.json"

# RAG CONFIG
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
