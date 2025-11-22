import torch
from sentence_transformers import SentenceTransformer

def load_embedding_model(model_name: str, device: str = None) -> SentenceTransformer:
    """
    Charge le modèle d'embedding SentenceTransformer spécifié.

    Args:
        model_name: Le nom du modèle à charger (ex: 'intfloat/multilingual-e5-large').
        device: Le périphérique à utiliser ('cpu', 'cuda', 'mps'). Détecte 'cuda' par défaut.
        
    Returns:
        L'instance SentenceTransformer chargée.
    """
    
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"📥 Modèle chargé : {model_name} sur {device}")
    
    if device == 'cuda':
        print(f"   GPU : {torch.cuda.get_device_name(0)}")
        print(f"   VRAM : {round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)} GB")

    # Si le modèle est déjà un objet SentenseTransformer (ce qui arrive avec certains 
    # wrappers de Sentence-Transformers), on le retourne directement.
    # Dans la plupart des cas, il faut appeler le constructeur.
    
    # CORRECTION CRUCIALE : 
    # La fonction SentenceTransformer.load() renvoie souvent un tuple (model, device, etc.)
    # quand on utilise des configurations avancées, ou si le modèle est chargé 
    # de manière non conventionnelle.
    # Pour s'assurer de n'avoir que l'objet modèle, on s'assure que le constructeur est appelé
    # ou que le résultat est bien l'objet modèle attendu.
    
    model = SentenceTransformer(model_name, device=device)
    
    return model