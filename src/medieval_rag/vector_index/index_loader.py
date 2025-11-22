import faiss
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import time

class IndexLoaderV3: # CLASSE RENOMMÉE EN V3
    """
    Classe pour charger l'index Faiss et les métadonnées pour la recherche.
    Utilise les vecteurs bruts NumPy et les métadonnées JSON pour reconstruire
    l'index Faiss en mémoire à chaque chargement.
    """

    def __init__(self, vectors_path: Path, metadata_path: Path, dimension: int):
        """
        Initialise l'IndexLoader et charge les données.

        Args:
            vectors_path: Chemin vers le fichier .npy des vecteurs bruts.
            metadata_path: Chemin vers le fichier .json des métadonnées des chunks.
            dimension: La dimension des vecteurs (e.g., 1024 pour e5-large).
        """
        self.vectors_path = vectors_path
        self.metadata_path = metadata_path
        self.dimension = dimension
        
        self.metadata: List[Dict[str, Any]] = []
        self.index: Optional[faiss.Index] = None
        self.vectors_np: Optional[np.ndarray] = None
        
        self._load_data()

    def _load_data(self):
        """Charge les vecteurs bruts et les métadonnées, puis reconstruit l'index Faiss."""
        
        # 1. Chargement des vecteurs (NumPy)
        print(f"   -> Chargement des vecteurs bruts NumPy depuis : {self.vectors_path}")
        try:
            self.vectors_np = np.load(self.vectors_path)
            self.vectors_np = self.vectors_np.astype('float32') # S'assurer du type Faiss
            print(f"   -> Vecteurs chargés (Shape: {self.vectors_np.shape})")
        except FileNotFoundError:
            raise FileNotFoundError(f"Fichier de vecteurs non trouvé : {self.vectors_path}")

        # 2. Chargement des métadonnées (JSON)
        print(f"   -> Chargement des métadonnées depuis : {self.metadata_path}")
        try:
            with self.metadata_path.open('r', encoding='utf-8') as f:
                self.metadata = json.load(f)
            print(f"   -> Métadonnées chargées ({len(self.metadata)} enregistrements)")
        except FileNotFoundError:
            raise FileNotFoundError(f"Fichier de métadonnées non trouvé : {self.metadata_path}")

        # 3. Reconstruction de l'index Faiss
        print("   -> Reconstruction de l'index Faiss en mémoire...")
        start_time = time.time()
        
        # Nous utilisons IndexFlatL2 pour une recherche exacte (robuste et simple)
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(self.vectors_np)
        
        end_time = time.time()
        print("Index Faiss réel créé (Dim: %d, Type: %s)" % (self.dimension, 'IndexFlatL2'))
        print(f"Ajout de {self.index.ntotal} vecteurs. Total actuel : {self.index.ntotal}")
        print(f"   -> Index Faiss reconstruit (Total items: {self.index.ntotal}) en {end_time - start_time:.2f}s.")


    def search(self, query_vector: List[float], k: int = 5, theme: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Recherche les K chunks les plus proches du vecteur de requête.
        Implémente un post-filtrage basé sur le thème.

        Args:
            query_vector: Le vecteur d'embedding de la requête.
            k: Le nombre de résultats à retourner.
            theme: (Optionnel) Thème sur lequel filtrer les chunks récupérés.

        Returns:
            Une liste des K chunks les plus pertinents (métadonnées) qui correspondent au thème.
        """
        if self.index is None or not self.metadata:
            raise RuntimeError("Index Faiss ou métadonnées non chargées. Exécutez _load_data().")

        # Conversion du vecteur de requête en format Faiss (1 x D, float32)
        query_np = np.array([query_vector], dtype='float32')

        # Faiss cherche toujours les K plus proches (indices)
        # D: distances, I: indices
        # Augmenter encore la recherche initiale pour être sûr de trouver des éléments.
        k_search = k * 10 if theme else k * 2 # Augmente à 10 fois k si un filtre est actif
        
        D, I = self.index.search(query_np, k_search) 

        retrieved_metadata: List[Dict[str, Any]] = []
        
        # Traitement des indices trouvés
        target_theme = theme.lower() if theme else None # Mettre le thème cible en minuscule une seule fois
        
        for index in I[0]:
            if index != -1 and index < len(self.metadata):
                chunk_meta = self.metadata[index]
                
                # --- LOGIQUE DE POST-FILTRAGE PAR THÈME (PLUS ROBUSTE) ---
                is_theme_match = True
                
                if target_theme:
                    chunk_theme = chunk_meta.get('theme')
                    
                    # VÉRIFICATION DE ROBUSTESSE : le thème doit être une chaîne
                    if not isinstance(chunk_theme, str):
                        is_theme_match = False
                    else:
                        # Comparaison effective (case-insensitive)
                        if chunk_theme.lower() != target_theme:
                            is_theme_match = False

                if is_theme_match:
                    retrieved_metadata.append(chunk_meta)
                    # On arrête dès qu'on a atteint le nombre 'k' requis
                    if len(retrieved_metadata) >= k:
                        break
        
        return retrieved_metadata

    def get_metadata(self) -> List[Dict[str, Any]]:
        """Retourne toutes les métadonnées chargées."""
        return self.metadata