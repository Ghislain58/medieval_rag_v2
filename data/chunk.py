from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Union

@dataclass
class Chunk:
    """
    Représente un petit extrait de texte (chunk) provenant d'un document source.
    Ce chunk est destiné à être transformé en vecteur d'embedding et stocke
    toutes les métadonnées nécessaires à la récupération (Retrieval).
    """
    
    # Contenu textuel de l'extrait
    text: str
    
    # Chemin du fichier source original (e.g., 'local/Mon_Livre.pdf')
    source: str
    
    # Titre du document (utile pour le prompt)
    title: str
    
    # Numéro de page ou de section de début
    page_start: Optional[Union[int, str]] = None
    
    # Numéro de page ou de section de fin
    page_end: Optional[Union[int, str]] = None
    
    # --- AJOUT IMPORTANT : CHAMPS DE FILTRAGE ---
    # Permet de filtrer les résultats sur des thèmes spécifiques (e.g., 'biologie', 'sociologie').
    theme: Optional[str] = None
    
    # Métadonnées supplémentaires (e.g., date, auteur)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convertit l'objet Chunk en dictionnaire pour la sérialisation (JSON)."""
        return {
            "text": self.text,
            "source": self.source,
            "title": self.title,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "theme": self.theme,
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Chunk':
        """Construit un objet Chunk à partir d'un dictionnaire (désérialisation)."""
        return cls(
            text=data.get("text", ""),
            source=data.get("source", ""),
            title=data.get("title", ""),
            page_start=data.get("page_start"),
            page_end=data.get("page_end"),
            theme=data.get("theme"),
            metadata=data.get("metadata", {})
        )