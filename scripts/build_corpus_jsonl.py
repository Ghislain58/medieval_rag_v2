from pathlib import Path
import sys
import json
import uuid
import yaml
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

# --- BLOC 1 : NOUVEAU DICTIONNAIRE DE CLASSIFICATION PAR MOT-CLÉ (11 THÈMES) ---
CHUNK_THEME_THRESHOLD = 5

THEME_KEYWORDS = {
    # 1. HISTOIRE_EGLISE_RELIGION (Fusionne Institutions, Cultes et Monachisme)
    "EGLISE_RELIGION": [
        "église", "églises", "ecclesia", "ecclesiae",
        "évêque", "évêques", "episcopus", "episcopi",
        "chapitre", "chanoine", "chanoines", "canonici",
        "diocèse", "diocèses", "dioecesis", "archidiacre", "archidiaconi",
        "monachisme", "moine", "moines", "monachus", "monachi",
        "abbaye", "abbé", "abbates", "prieur", "prieuré", "prior", "prioratus",
        "culte", "liturgie", "relique", "pèlerinage",
        "sanctus", "sancti", "autel", "altare", "sacristie", "clergé", "curé",
        "christianisme", "saint", "sainte", "ermite", "hérésie", "hérésies"
    ],
    # 2. HISTOIRE_POLITIQUE_GOUVERNEMENT (Centralise Pouvoir, Fisc, Administration)
    "POLITIQUE_GOUVERNEMENT": [
        "roi", "rois", "reine", "regnum", "monarchie",
        "duché", "duc", "duchés", "comte", "comes", "vicomte", "vicecomes", "prince", "princes",
        "seigneur", "seigneurs", "dominus", "dominii", "aristocratie", "lignage",
        "pouvoir", "autorité", "administration", "gouvernement",
        "charte", "chartes", "édit", "ordonnance", "capitulaire", "décret", "diplomatique",
        "fisc", "trésor", "fiscalité royale", "prévôt", "bailli", "officier", "officials", "chancellerie"
    ],
    # 3. HISTOIRE_SOCIALE_DEMOGRAPHIE (Gestion des statuts, populations, habitat)
    "SOCIALE_DEMOGRAPHIE": [
        "famille", "familles", "lignage", "parenté", "maisonnée", "foyer",
        "population", "démographie", "homme", "femme", "enfant",
        "liberi homines", "servus", "servi", "serf", "serfs",
        "colonus", "coloni", "tenancier", "tenanciers", "communauté", "villageois",
        "habitat", "hameau", "village", "villa", "villae", "statut social", "hiérarchie"
    ],
    # 4. HISTOIRE_ECONOMIQUE_RURALE (Agriculture, Foncier, Redevances)
    "ECONOMIQUE_RURALE": [
        "mansus", "manse", "manses", "mansi",
        "terra", "terres", "ager", "agri", "seigneurie foncière", "domaine", "dominical",
        "vigne", "vin", "vignoble", "vinea", "vineae", "prairie", "pâturage", "silva", "forêt",
        "récolte", "moisson", "vendange", "agriculture", "élevage", "paysan", "laboureur",
        "cens", "census", "censum", "redevance", "dîme", "decima", "décimes",
        "corvée", "corvées", "rente", "fermage", "commerce", "marché", "monnaie", "denier"
    ],
    # 5. HISTOIRE_TERRITOIRES_GEOGRAPHIE (Toponymie, Limites spatiales)
    "TERRITOIRES_GEOGRAPHIE": [
        "vicaria", "pagus", "comitatus", "terminus", "fines", "finibus",
        "vicus", "territoire", "terroir", "contrée", "montagne", "rivière", "forêt", "colline",
        "chemin", "via publica", "route", "limite", "frontière",
        "toponymie", "toponyme", "lieu-dit", "localisation", "carte", "plan", "géographie", "pays"
    ],
    # 6. HISTOIRE_DROIT_JUSTICE (Lois, Procédures, Litiges)
    "DROIT_JUSTICE": [
        "justice", "tribunal", "tribunaux", "juridiction", "juridictions",
        "procès", "procédure", "litige", "loi", "lois", "droit", "serment", "foedus", "fides",
        "coutume", "consuetudo", "jugement", "sentence", "sententia",
        "arbitrage", "médiation", "héritage", "succession", "testament",
        "placitum", "curia", "judicium", "notaire", "instrument", "donation", "vente", "vidimus"
    ],
    # 7. BIOLOGIE_ANTHROPOLOGIE (Séparé de Social pour les études des corps/santé)
    "BIOLOGIE_ANTHROPOLOGIE": [
        "ossement", "ossements", "squelette", "squelettes", "anthropologie", "taille", "tailles",
        "paléopathologie", "maladie", "maladies", "crâne", "crânes", "cimetière", "sépulture",
        "analyse biologique", "restes humains", "santé", "médecine", "corps", "épidémie"
    ],
    # 8. GENEALOGIE_ONOMASTIQUE (Identité et Filation)
    "GENEALOGIE_ONOMASTIQUE": [
        "filius", "filia", "pater", "mater", "gens", "lignage", "parenté",
        "nom de famille", "anthroponyme", "toponyme", "microtoponyme",
        "Bertrannus", "Bertrandus", "variantes", "forma canonica",
        "dénomination latine", "cognomina", "prénom", "surnom", "ascendance", "descendance"
    ],
    # 9. ARCHEOLOGIE_DE_TERRAIN (Méthode de fouille et mobilier)
    "ARCHEOLOGIE_TERRAIN": [
        "fouille", "sondage", "stratigraphie", "céramique", "mobilier archéologique",
        "nécropole", "sépulture", "niveau archéologique", "phase d’occupation",
        "tranchée", "couche", "structure", "datation", "site archéologique", "vestige", "sol"
    ],
    # 10. ARCHEOLOGIE_BATI_ARCHITECTURE (Analyse des structures, églises et châteaux)
    "ARCHEOLOGIE_BATI_ARCHITECTURE": [
        "nef", "choeur", "transept", "abside", "chapiteau", "pilier", "colonne",
        "voûte", "arc", "arc doubleau", "contrefort", "arc-boutant", "tour", "clocher",
        "portail", "maçonnerie", "appareil", "parement", "fondation", "élévation",
        "roman", "gothique", "analyse du bâti", "château", "fortification", "enceinte", "mur", "toit"
    ],
    # 11. HISTOIRE_ART_ICONOGRAPHIE
    "HISTOIRE_ART_ICONOGRAPHIE": [
        "iconographie", "iconographique", "peinture murale", "fresque",
        "sculpture", "statue", "chapiteau", "tympan", "frise", "vitrail", "verrière",
        "ateliers", "maîtres", "style roman", "style gothique", "programme iconographique",
        "art", "ornement", "artiste", "représentation", "imaginaire"
    ],
    # 12. HISTOIRE_ECRITURE_MEMOIRE_HISTORIOGRAPHIE (Nouveau, pour l'étude des sources elles-mêmes)
    "ECRITURE_MEMOIRE_HISTORIOGRAPHIE": [
        "charte", "acte", "diplomatique", "formule", "notum sit",
        "ad futuram rei memoriam", "préambule", "prologue", "copie", "remaniement",
        "authenticité", "rédacteur", "compilateur", "mémoire", "tradition",
        "historiographie", "analyse des sources", "critique des sources", "paléographie", "scriptorium", "manuscrit", "codex", "chronique"
    ]
}

# --- BLOC 2 : FONCTION DE CLASSIFICATION AU NIVEAU DU CHUNK (INCHANGÉ) ---
def classify_chunk_theme(chunk_text: str) -> str:
    """
    Attribue un thème basé sur une analyse des mots-clés présents dans
    un seul fragment de texte (chunk).
    """
    processed_text = chunk_text.lower()
    # Initialisation avec tous les thèmes
    theme_counts = {theme: 0 for theme in THEME_KEYWORDS}

    # Comptage des occurrences de mots-clés par thème
    for theme, keywords in THEME_KEYWORDS.items():
        count = 0
        for keyword in keywords:
            # Compte le nombre d'occurrences pour chaque mot-clé
            count += processed_text.count(keyword)
        theme_counts[theme] = count
    
    # Trouver le thème avec le plus grand nombre d'occurrences
    best_theme = "histoire_generale"
    max_count = 0
    
    for theme, count in theme_counts.items():
        if count > max_count:
            max_count = count
            best_theme = theme
        
    # Le seuil minimum est de 5 pour qu'un thème spécialisé l'emporte
    if max_count < CHUNK_THEME_THRESHOLD:
        return "histoire_generale"
    
    return best_theme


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
    
    print("🚀 Construction du corpus JSONL (RAG enrichi avec CLASSIFICATION PAR CHUNK - V6)")
    print(f"   -> Nombre de thèmes actifs : {len(THEME_KEYWORDS)} (+ histoire_generale)")
    print(f"   -> Seuil de classification par chunk : {CHUNK_THEME_THRESHOLD}")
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
    
    model = load_embedding_model(model_name)
    embedder = Embedder(model)
    
    # ------------------------------------------------------------------
    # 2. Traitement des documents
    # ------------------------------------------------------------------

    from tqdm.auto import tqdm 

    documents_iterator = iter_documents(local_pdf_dir, gallica_pdf_dir)
    
    nb_docs = 0
    nb_chunks_total = 0
    theme_distribution: Dict[str, int] = {} # Pour voir la répartition finale des thèmes

    with output_jsonl.open("w", encoding="utf-8") as f_out:
        document_list = list(documents_iterator)
        total_documents = len(document_list)

        for doc in tqdm(document_list, desc="Documents traités"):
            nb_docs += 1
            
            print(f"   ➡️ Découpage et classification par chunk pour document : {doc['doc_id']}")

            # 1. Découpage en chunks
            chunks = chunk_document(doc)
            
            if not chunks:
                print(f"   ⚠️ Document ignoré : {doc['doc_id']} (aucun chunk n'a pu être créé)")
                continue

            # 2. Filtrage et Préparation pour l'Embedding
            texts_to_embed: List[str] = []
            valid_chunks = []
            
            for chunk in chunks:
                raw_text = chunk.get("text")
                
                if isinstance(raw_text, str) and raw_text.strip():
                    # Classification de chaque chunk ici
                    chunk_theme = classify_chunk_theme(raw_text)
                    chunk["theme"] = chunk_theme # Ajout du thème au dictionnaire de chunk
                    theme_distribution[chunk_theme] = theme_distribution.get(chunk_theme, 0) + 1

                    texts_to_embed.append(raw_text)
                    valid_chunks.append(chunk)
                else:
                    if raw_text is not None and not isinstance(raw_text, str):
                         print(f"   ⚠️ Type de chunk invalide (non-string) trouvé dans {doc['doc_id']}. Type: {type(raw_text)}")
                    
            if not texts_to_embed:
                print(f"   ⚠️ Document ignoré : {doc['doc_id']} (chunks vides ou invalides après nettoyage)")
                continue
            
            print(f"   ➡️ Embedding de {len(texts_to_embed)} chunks pour document : {doc['doc_id']}")
                
            # 3. Embedding 
            try:
                embeddings = embedder.embed_texts(texts_to_embed)
            except Exception as e:
                print(f"❌ ERREUR D'EMBEDDING sur le document {doc['doc_id']} (Nombre de chunks: {len(texts_to_embed)}).")
                print(f"   Erreur: {e}")
                print("   Skipping ce document et continuant...")
                continue

            # 4. Écriture du JSONL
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
                    "theme": chunk["theme"], 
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
    print("\n📊 Distribution des thèmes (par chunk) :")
    # Afficher la distribution des thèmes par ordre décroissant
    sorted_distribution = sorted(theme_distribution.items(), key=lambda item: item[1], reverse=True)
    for theme, count in sorted_distribution:
        print(f"   - {theme.ljust(30)}: {count} chunks")


if __name__ == "__main__":
    main()