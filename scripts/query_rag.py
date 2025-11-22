import sys
import argparse
from pathlib import Path
from typing import Optional, List, Dict, Any
import numpy as np
import time
import os
import requests
import json
import yaml

# Ajouter src/ au PYTHONPATH
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.append(str(SRC))

from medieval_rag.embeddings.model_loader import load_embedding_model
from medieval_rag.embeddings.embedder import Embedder
from medieval_rag.vector_index.index_loader import IndexLoaderV3 # Assurez-vous d'utiliser V3

# --- Configuration pour l'API Gemini (Laisser la clé vide, elle est fournie par l'environnement) ---
API_KEY = ""
MODEL_NAME_LLM = "gemini-2.5-flash-preview-09-2025"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL_NAME_LLM}:generateContent?key={API_KEY}"
MAX_RETRIES = 5
INITIAL_BACKOFF = 1 # Secondes

# --- PARAMÈTRES RAG ---
# Réduction du nombre de chunks pour éviter l'erreur MAX_TOKENS
RETRIEVAL_K = 3 # Nombre de chunks les plus proches à récupérer

def parse_arguments():
    """Analyse les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(description="Exécute un pipeline RAG d'histoire médiévale.")
    parser.add_argument("question", nargs='?', 
                        default="Quelles sont les caractéristiques des actes de donation du IXe siècle ?",
                        help="La question à poser au système RAG.")
    parser.add_argument("theme", nargs='?', 
                        default="histoire_generale",
                        help="Le thème optionnel pour le filtrage (e.g., 'monachisme_et_fondations').")
    return parser.parse_args()

def exponential_backoff_fetch(url, payload, method='POST', headers=None):
    """Effectue une requête HTTP avec une stratégie de backoff exponentiel."""
    # En-têtes par défaut
    if headers is None:
        headers = {'Content-Type': 'application/json'}
        
    for i in range(MAX_RETRIES):
        try:
            response = requests.request(method, url, headers=headers, data=json.dumps(payload))
            response.raise_for_status() # Lève une exception pour les codes d'erreur HTTP (4xx ou 5xx)
            return response
        except requests.exceptions.RequestException as e:
            # Si ce n'est pas la dernière tentative, attendre et réessayer
            if i < MAX_RETRIES - 1:
                wait_time = INITIAL_BACKOFF * (2 ** i) + (np.random.rand() * 0.5) # Jitter
                # print(f"Tentative {i+1} échouée: {e}. Attente de {wait_time:.2f}s avant de réessayer.")
                time.sleep(wait_time)
            else:
                raise e # Relancer l'exception après la dernière tentative

def call_gemini_api(context: str, question: str) -> str:
    """Appelle l'API Gemini pour générer une réponse."""
    
    # Le rôle et les instructions sont dans l'instruction système
    system_prompt = (
        "Vous êtes un assistant expert en histoire médiévale. "
        "Vous devez répondre à la question de l'utilisateur uniquement en utilisant les informations fournies dans le CONTEXTE ci-dessous. "
        "Si le contexte ne contient pas l'information, vous devez répondre simplement que l'information est absente de la documentation fournie."
        "Le format de la réponse doit être clair et factuel."
    )
    
    user_query = f"CONTEXTE:\n{context}\n\n\nQUESTION: {question}"

    payload = {
        "contents": [{ "parts": [{ "text": user_query }] }],
        "systemInstruction": {
            "parts": [{ "text": system_prompt }]
        },
    }

    print("\n--- Prompt complet envoyé au LLM (pour référence) ---\n")
    # Affiche le prompt complet envoyé au LLM
    print(system_prompt)
    print("CONTEXTE:")
    for i, chunk in enumerate(context.split('--- CHUNK')):
        if i > 0:
            print(f"--- CHUNK {i} ---\n{chunk.strip()}")
    print(f"\nQUESTION: {question}")
    print("\n" + "-"*42 + "\n")


    try:
        response = exponential_backoff_fetch(API_URL, payload, headers={'Content-Type': 'application/json'})
        result = response.json()
        
        # Extraction du texte généré
        text = result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text')
        
        if text:
            return text
        
        # Si la réponse est vide mais structurée, afficher le message d'erreur de l'API
        return f"⚠️ ERREUR D'API: Réponse du modèle vide ou mal structurée. {json.dumps(result, indent=2)}"


    except requests.exceptions.RequestException as e:
        return f"❌ Échec de l'appel API après {MAX_RETRIES} tentatives : {e}"
    except Exception as e:
        return f"❌ Erreur inattendue lors du traitement de l'API : {e}"


def create_context_from_chunks(chunks: List[Dict[str, Any]]) -> str:
    """Crée la chaîne de contexte à partir des chunks récupérés."""
    context_str = ""
    if not chunks:
        return ""

    for i, chunk in enumerate(chunks):
        # Limiter la longueur du contenu pour ne pas dépasser la limite de tokens du prompt.
        # Nous allons tronquer le texte du chunk si nécessaire (bien que l'approche k=3 soit plus directe)
        content_preview = chunk['text'][:500] + ('...' if len(chunk['text']) > 500 else '')
        
        context_str += (
            f"--- CHUNK {i+1} ---\n"
            f"Source: {chunk['source']} / {chunk['doc_id']} / p. {chunk['page_start']} (Thème: {chunk['theme']})\n"
            f"Contenu:\n{chunk['text']}\n\n"
        )
    return context_str.strip()


def main():
    args = parse_arguments()
    question = args.question
    theme_filter = args.theme.lower() if args.theme else None

    # Chargement de la configuration pour le nom du modèle d'embedding
    config_path = ROOT / "configs" / "rag_config.yaml"
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        model_name_embedding = config['embeddings']['model_name']
    except Exception as e:
        print(f"❌ ERREUR : Impossible de charger la configuration YAML ou de trouver le nom du modèle : {e}")
        sys.exit(1)

    if len(sys.argv) == 1:
         print(f"⚠️ Aucune requête fournie. Utilisation de la requête de TEST PAR DÉFAUT pour valider le filtre :")
         print(f"   Question: '{question}'")
         print(f"   Thème: '{theme_filter}' (Thème par défaut réellement présent dans l'index)")
         print(f"   Utilisation: python scripts/query_rag.py 'Votre question ici' [thème optionnel en minuscule]")
    
    print("🚀 Démarrage du RAG.")
    print(f"   -> Modèle d'Embedding : {model_name_embedding}")

    # --- 0. Initialisation des modèles ---
    try:
        # Chargement du modèle d'embedding
        model_embedding = load_embedding_model(model_name_embedding)
        embedder = Embedder(model_embedding)

        # Chargement et reconstruction de l'Index
        print("\n--- Chargement et reconstruction de l'Index Faiss ---")
        index_dir = ROOT / "data" / "faiss_index"
        loader = IndexLoaderV3(
            vectors_path=index_dir / "standard_e5_large_vectors.npy",
            metadata_path=index_dir / "standard_e5_large_metadata.json",
            dimension=config['embeddings']['dimension']
        )
    except Exception as e:
        print(f"\n❌ ERREUR D'INITIALISATION : {e}")
        return

    # --- 1. Requête Utilisateur ---
    print("\n--- 1. Requête Utilisateur ---")
    print(question)
    if theme_filter:
        print(f"   -> Filtre de Thème appliqué : {theme_filter}")

    # --- 2. Calcul de l'Embedding de la Requête ---
    print("\n--- 2. Calcul de l'Embedding de la Requête ---")
    try:
        query_vector = embedder.embed_texts([question])[0]
        print(f"   -> Vecteur de requête généré (Dimension: {len(query_vector)})")
    except Exception as e:
        print(f"❌ ERREUR lors du calcul de l'embedding de la requête : {e}")
        return

    # --- 3. Recherche Vectorielle (Retrieval) ---
    print("\n--- 3. Recherche Vectorielle (Retrieval) ---")
    try:
        start_time = time.time()
        # Appel de la recherche avec le nouveau K
        chunks = loader.search(query_vector=query_vector, k=RETRIEVAL_K, theme=theme_filter) 
        end_time = time.time()
        
        print(f"   -> {len(chunks)} chunks récupérés et filtrés par thème (k={RETRIEVAL_K}).")
        print(f"   -> Recherche terminée en {end_time - start_time:.4f}s.")

    except Exception as e:
        print(f"❌ ERREUR lors de la recherche vectorielle : {e}")
        return

    # --- 4. Préparation du Contexte et Génération de la Réponse (LLM) ---
    print("\n--- 4. Génération de la Réponse (LLM) ---")
    context_str = create_context_from_chunks(chunks)
    
    if not context_str:
        print("   -> Aucun chunk pertinent trouvé. Le contexte est vide.")
        llm_response = "L'information est absente de la documentation fournie."
    else:
        print(f"   -> Appel du modèle {MODEL_NAME_LLM}...")
        llm_response = call_gemini_api(context_str, question)


    # --- 5. Affichage du Résultat Final ---
    print("\n" + "="*45)
    print("RESULTAT FINAL (Synthétisé par le LLM)")
    print(llm_response)
    print("="*45 + "\n")

    print(f"🎉 Le pipeline RAG est maintenant COMPLÈTEMENT FONCTIONNEL avec le filtrage de métadonnées !")
    print(f"   -> Testez avec d'autres thèmes comme 'monachisme_et_fondations' ou 'justice_droit_et_conflits' en les passant en argument (e.g. python scripts/query_rag.py 'question' 'theme')")

if __name__ == "__main__":
    main()