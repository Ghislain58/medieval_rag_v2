import faiss
import json
from pathlib import Path
from typing import List, Dict, Any
import numpy as np

class FaissIndexer:
    """
    Encapsule la logique de construction, d'ajout et de sauvegarde
    d'un index Faiss.
    """

    def __init__(self, dimension: int, index_type: str = "IndexFlatL2"):
        """
        Initialise l'indexer.

        Args:
            dimension: La dimension des vecteurs d'embedding.
            index_type: Le type d'index Faiss à utiliser (par défaut IndexFlatL2
                        pour la recherche exacte en petit corpus).
        """
        self.dimension = dimension
        self.index_type = index_type
        self.index: faiss.Index = self._create_index()
        self.total_vectors = 0
        print(f"Index Faiss réel créé (Dim: {dimension}, Type: {index_type})")

    def _create_index(self) -> faiss.Index:
        """Crée l'objet index Faiss en fonction du type spécifié."""
        if self.index_type == "IndexFlatL2":
            # Index simple pour la recherche par distance L2 (similaire à cosinus sur vecteurs normalisés)
            return faiss.IndexFlatL2(self.dimension)
        
        # Ajoutez ici d'autres types d'index si nécessaire.
        raise ValueError(f"Type d'index Faiss non supporté : {self.index_type}")


    def add(self, vectors: np.ndarray):
        """
        Ajoute un lot de vecteurs à l'index.

        Args:
            vectors: Matrice NumPy 2D des vecteurs à ajouter (N x D).
        """
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(f"La matrice de vecteurs doit être de dimension 2D (N x {self.dimension}).")

        # Faiss exige des float32
        vectors = vectors.astype('float32')

        self.index.add(vectors)
        self.total_vectors = self.index.ntotal
        print(f"Ajout de {vectors.shape[0]} vecteurs. Total actuel : {self.total_vectors}")


    def save_index(self, path: Path):
        """
        Sauvegarde l'index Faiss dans un fichier binaire.

        Args:
            path: Chemin de sauvegarde (doit inclure le nom du fichier .faiss).
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Modification: Utiliser faiss.write_index directement avec le chemin
        # pour éviter tout problème de conversion de Path.
        faiss.write_index(self.index, str(path))
        print(f"Sauvegarde de l'index Faiss terminée à {path}. (Total: {self.total_vectors} vecteurs)")


    def save_metadata(self, metadata: List[Dict[str, Any]], path: Path):
        """
        Sauvegarde les métadonnées des chunks dans un fichier JSON.

        Args:
            metadata: Liste des dictionnaires de métadonnées.
            path: Chemin de sauvegarde (doit inclure le nom du fichier .json).
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        print(f"Sauvegarde des métadonnées Faiss terminée à {path}. (Total: {len(metadata)} enregistrements)")