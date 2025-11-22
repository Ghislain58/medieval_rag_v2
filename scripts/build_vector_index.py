from pathlib import Path
import sys
import json
import numpy as np
import time
from typing import List, Dict, Any

# Ajouter src/ au PYTHONPATH
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.append(str(SRC))

from medieval_rag.embeddings.model_loader import load_embedding_model
from medieval_rag.vector_index.faiss_indexer import FaissIndexer
from medieval_rag.embeddings.embedder import Embedder # Import non utilisé mais utile pour référence

# ------------------------------------------------------------------
# 1. Configuration et chemins
# ------------------------------------------------------------------

def load_chunks_from_jsonl(file_path: Path) -> List[Dict[str, Any]]:
    """Charge les chunks depuis un fichier JSONL."""
    chunks = []
    print(f"Chargement des chunks depuis {file_path}...")
    try:
        with file_path.open('r', encoding='utf-8') as f:
            for line in f:
                try:
                    chunk = json.loads(line)
                    # Vérification des champs critiques (texte et embedding)
                    if 'text' in chunk and 'embedding' in chunk:
                        chunks.append(chunk)
                    else:
                        print(f"⚠️ Chunk ignoré : champ 'text' ou 'embedding' manquant.")
                except json.JSONDecodeError:
                    print(f"⚠️ Ligne JSON invalide trouvée et ignorée.")
    except FileNotFoundError:
        print(f"❌ ERREUR : Fichier de chunks non trouvé : {file_path}")
        sys.exit(1)
        
    print(f"✅ {len(chunks)} chunks chargés.")
    return chunks

def extract_data_for_index(chunks: List[Dict[str, Any]]):
    """Sépare les embeddings des métadonnées."""
    embeddings = []
    metadata = []
    
    for chunk in chunks:
        # 1. Extraire et convertir l'embedding
        # S'assurer que l'embedding est une liste de floats pour numpy
        emb = chunk.get('embedding', [])
        embeddings.append(emb)

        # 2. Créer les métadonnées pour la sauvegarde
        # Nous sauvons la ligne complète moins le champ 'embedding'
        meta = {k: v for k, v in chunk.items() if k != 'embedding'}
        metadata.append(meta)

    # Conversion finale en NumPy array de type float32 (requis par Faiss)
    embeddings_np = np.array(embeddings, dtype=np.float32)

    return embeddings_np, metadata

# ------------------------------------------------------------------
# 2. Exécution principale
# ------------------------------------------------------------------

def main():
    # Chemins basés sur la convention 'standard'
    chunks_jsonl_path = ROOT / "data" / "chunks" / "standard" / "corpus_chunks.jsonl"
    output_dir = ROOT / "data" / "faiss_index"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Noms de fichiers pour la configuration e5-large
    index_vectors_path = output_dir / "standard_e5_large_vectors.npy"
    index_metadata_path = output_dir / "standard_e5_large_metadata.json"

    print("🚀 Démarrage de la construction de l'index vectoriel.")
    print(f"Entrée JSONL : {chunks_jsonl_path}")

    # 1. Chargement des chunks et extraction des données
    chunks = load_chunks_from_jsonl(chunks_jsonl_path)
    if not chunks:
        print("Opération annulée : aucun chunk à traiter.")
        return

    vectors_np, metadata = extract_data_for_index(chunks)
    dimension = vectors_np.shape[1]
    total_items = vectors_np.shape[0]

    print(f"   → Données extraites (Items: {total_items}, Dimension: {dimension})")
    
    # 2. Sauvegarde des vecteurs NumPy
    print(f"   → Sauvegarde des vecteurs bruts NumPy dans : {index_vectors_path}")
    np.save(index_vectors_path, vectors_np)
    
    # 3. Sauvegarde des métadonnées JSON
    print(f"   → Sauvegarde des métadonnées JSON dans : {index_metadata_path}")
    # Sauvegarde du fichier JSON simple, contenant désormais le champ 'theme'
    with index_metadata_path.open('w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4)
    
    # 4. Construction et vérification de l'index Faiss
    print("\n--- Construction de l'Index Faiss (en mémoire pour vérification) ---")
    
    # FaissIndexer est utilisé pour créer l'index IndexFlatL2
    indexer = FaissIndexer(dimension=dimension)
    start_time = time.time()
    indexer.add(vectors_np)
    end_time = time.time()
    
    print(f"   → Index Faiss construit ({indexer.index.ntotal} éléments) en {end_time - start_time:.2f}s.")
    
    # Le fichier FAISS binaire (.index) n'est plus sauvegardé pour éviter les problèmes de compatibilité.
    # L'IndexLoader le reconstruit à partir du .npy à chaque chargement.

    print("\n✅ Construction de l'index vectoriel terminée.")
    print("   N'oubliez pas de re-tester le RAG avec un filtre de thème !")


if __name__ == "__main__":
    main()