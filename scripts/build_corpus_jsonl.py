from pathlib import Path
import sys
import json
import uuid
import yaml # Import de yaml
from typing import Dict, Any, List

# Ajouter src/ au PYTHONPATH
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.append(str(SRC))

from medieval_rag.ingestion.loaders import iter_documents
from medieval_rag.ingestion.chunker import chunk_document
from medieval_rag.embeddings.model_loader import load_embedding_model
from medieval_rag.embeddings.embedder import Embedder

# Nouveau : enrichissement des entités lexicales
from medieval_rag.enrichment.entities import (
    load_entity_lexicon,
    _compile_lexicon_patterns,
    enrich_chunk_record_with_entities,
)

# --- NOUVEAU : FONCTION DE CLASSIFICATION SIMPLIFIÉE ---
def classify_document_theme(doc: Dict[str, Any]) -> str:
    """
    Attribue un thème basé sur la source ou le titre du document.
    Ceci est une logique d'attribution simplifiée qui DOIT être remplacée
    par une classification plus sophistiquée si nécessaire.
    """
    title = doc.get("title", "").lower()
    source = doc.get("source", "").lower()

    if "biologie" in title or "anthropologie" in title:
        return "biologie"
    if "sociologie" in title or "sociale" in title:
        return "sociologie"
    if "politique" in title or "gouvernement" in title:
        return "politique"
        
    # Thème par défaut si aucun mot-clé n'est trouvé
    # CORRECTION : Utiliser un nom ASCII en minuscules pour la cohérence
    return "histoire_generale"


def main():
    data_root = Path("data")
    local_pdf_dir = data_root / "sources" / "local" / "pdf"
    gallica_pdf_dir = data_root / "sources" / "bnf_gallica" / "pdf"

    output_dir = data_root / "chunks" / "standard"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = output_dir / "corpus_chunks.jsonl"
    
    # ------------------------------------------------------------------
    # 1. Configuration et chargement des dépendances
    # ------------------------------------------------------------------
    
    # CHARGEMENT DE LA CONFIGURATION
    config_path = ROOT / "configs" / "rag_config.yaml"
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        model_name = config['embeddings']['model_name']
    except Exception as e:
        print(f"❌ ERREUR : Impossible de charger la configuration YAML ou de trouver le nom du modèle : {e}")
        sys.exit(1)
        
    use_entities = True
    
    print("🚀 Construction du corpus JSONL (RAG enrichi avec THÈME)")
    print(f"📂 Dossiers PDF :")
    print(f"   - Local   : {local_pdf_dir}")
    print(f"   - Gallica : {gallica_pdf_dir}")
    print(f"   - Sortie  : {output_jsonl}")
    print(f"⚙️  Enrichissement entités activé : {use_entities}")

    lexicon: Dict[str, Any] = {}
    lexicon_patterns: Dict[str, Any] = {}
    if use_entities:
        try:
            lexicon = load_entity_lexicon(ROOT / "mes_documents_historiques" / "entity_lexicon_v3.json")
            
            # Correction : gestion des cas où le lexique n'a pas été généré ou est vide
            if any(len(v) > 0 for v in lexicon.values()):
                lexicon_patterns = _compile_lexicon_patterns(lexicon)
            
            n_persons = len(lexicon.get("persons", []))
            n_places = len(lexicon.get("places", []))
            n_years = len(lexicon.get("years", []))
            
            n_total_forms = sum(len(p) for p in lexicon_patterns.values())
            print(f"   → Entités compilées : {n_total_forms} formes uniques (P:{n_persons}, L:{n_places}, A:{n_years})")
            
        except Exception as e:
            print(f"⚠️ Erreur de chargement/compilation du lexique d'entités: {e}")
            use_entities = False
    
    # CORRECTION ICI : Passer le nom du modèle
    model = load_embedding_model(model_name)
    embedder = Embedder(model)
    
    # ------------------------------------------------------------------
    # 2. Traitement des documents
    # ------------------------------------------------------------------

    from tqdm.auto import tqdm 

    documents_iterator = iter_documents(local_pdf_dir, gallica_pdf_dir)
    
    nb_docs = 0
    nb_chunks_total = 0

    with output_jsonl.open("w", encoding="utf-8") as f_out:
        for doc in tqdm(documents_iterator, desc="Documents traités"):
            nb_docs += 1
            
            # 1. Classification du document pour obtenir le thème
            doc_theme = classify_document_theme(doc)
            print(f"   -> Thème du document '{doc['doc_id']}' : {doc_theme}")

            # 2. Découpage en chunks
            chunks = chunk_document(doc)
            
            if not chunks:
                print(f"   ⚠️ Document ignoré : {doc['doc_id']} (aucun chunk n'a pu être créé)")
                continue

            # 3. FILTRAGE ROBUSTE et CONTRÔLE DE TYPE STRICT
            texts_to_embed: List[str] = []
            valid_chunks = []
            
            for chunk in chunks:
                raw_text = chunk.get("text")
                
                # Contrôle de type STRICT : s'assurer que c'est une chaîne non vide après strip
                if isinstance(raw_text, str) and raw_text.strip():
                    texts_to_embed.append(raw_text)
                    valid_chunks.append(chunk)
                else:
                    # Log uniquement si le type n'est pas une chaîne ou si elle est vide
                    if raw_text is not None and not isinstance(raw_text, str):
                         print(f"   ⚠️ Type de chunk invalide (non-string) trouvé dans {doc['doc_id']}. Type: {type(raw_text)}")
                    
            if not texts_to_embed:
                print(f"   ⚠️ Document ignoré : {doc['doc_id']} (chunks vides ou invalides après nettoyage)")
                continue
            
            # DEBUG : Afficher l'ID du document en cours avant l'appel critique
            print(f"   ➡️ Embedding de {len(texts_to_embed)} chunks pour document : {doc['doc_id']}")
                
            # 4. Embedding (AVEC try/except pour sauter le document fautif)
            try:
                embeddings = embedder.embed_texts(texts_to_embed)
            except Exception as e:
                 # Si l'erreur se reproduit ici, nous savons que le problème est dans texts_to_embed
                print(f"❌ ERREUR D'EMBEDDING sur le document {doc['doc_id']} (Nombre de chunks: {len(texts_to_embed)}).")
                print(f"   Erreur: {e}")
                print("   Skipping ce document et continuant...")
                continue # Passer au document suivant en cas d'échec

            # 5. Écriture du JSONL
            for chunk_idx, (chunk, emb) in enumerate(zip(valid_chunks, embeddings)):
                record = {
                    "chunk_id": str(uuid.uuid4()),
                    "doc_id": doc["doc_id"],
                    "source": doc["source"],
                    "ark": doc.get("ark"),
                    "title": doc.get("title"),
                    "page_start": chunk["page_start"],
                    "page_end": chunk["page_end"],
                    "text": chunk["text"],
                    "entities": None,
                    "year_min": None,
                    "year_max": None,
                    # NOUVEAU CHAMP : Ajout du thème du document à chaque chunk
                    "theme": doc_theme, 
                    "embedding": emb, 
                }

                if use_entities and lexicon_patterns:
                    try:
                        record = enrich_chunk_record_with_entities(record, lexicon_patterns)
                    except Exception as e:
                        print(f"⚠️ Erreur enrichissement entités sur {doc['doc_id']} : {e}")

                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

            nb_chunks_total += len(valid_chunks)

    print("\n✅ Terminé.")
    print(f"   Documents traités : {nb_docs}")
    print(f"   Chunks totaux     : {nb_chunks_total}")


if __name__ == "__main__":
    main()