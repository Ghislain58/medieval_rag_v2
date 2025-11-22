from __future__ import annotations

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    """
    Wrapper autour de SentenceTransformer pour gérer l'encodage des textes.
    """

    def __init__(self, model: SentenceTransformer) -> None:
        self.model = model

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Calcule les embeddings pour une liste de chaînes de caractères.
        """
        if not texts:
            return []
            
        # NOUVELLE LIGNE DE DEBUG (Vérification de l'input au modèle)
        # S'il y a un problème de type, c'est ici qu'il se produit.
        if texts[0] == "":
            print("❌ ERREUR DE DEBUG : Première chaîne du batch vide !")
            # Cela ne devrait JAMAIS arriver si build_corpus_jsonl.py est correct.
            raise ValueError("Input batch contient une chaîne vide malgré le filtrage.")


        batch_emb: np.ndarray = self.model.encode(
            texts,
            batch_size=32, # Taille par défaut pour un bon compromis VRAM/vitesse
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True, # Très important pour les modèles e5
        )

        # Convertir en liste de listes de float pour la sérialisation JSON
        return batch_emb.tolist()