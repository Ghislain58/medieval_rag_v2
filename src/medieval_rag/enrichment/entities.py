from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import re


def _clean_lexicon_entries(entries: List[str],
                           min_len: int = 3,
                           drop_if_numeric: bool = True) -> List[str]:
    """
    Nettoie une liste brute venant du JSON :
      - strip espaces, ;, - en début/fin
      - supprime les entrées vides
      - optionnel : supprime les entrées purement numériques (ex: "1199)")
      - filtre les entrées trop courtes (min_len)
    """
    cleaned: List[str] = []

    for raw in entries:
        if raw is None:
            continue

        s = str(raw).strip()

        # enlève ponctuation/pollution typique en début/fin
        s = re.sub(r'^[\s;,\-]+', '', s)
        s = re.sub(r'[\s;,\-]+$', '', s)
        s = s.strip()

        if not s:
            continue

        # supprime les ")"
        s = s.replace(')', '').strip()

        # si c'est purement numérique → on jette (ça ira dans "years", pas ici)
        if drop_if_numeric and re.fullmatch(r'\d+', s):
            continue

        # filtre les trucs trop courts
        if len(s) < min_len:
            continue

        cleaned.append(s)

    # déduplication
    uniq: List[str] = []
    for s in cleaned:
        if s not in uniq:
            uniq.append(s)

    return uniq


def load_entity_lexicon(jsonl_path: Path) -> Dict[str, List[str]]:
    """
    Charge le lexique d'entités (persons, places, years) depuis un JSON v3
    (celui généré par build_entity_lexicon_v3.py).
    """
    if not jsonl_path.exists():
        print(f"⚠️ Lexique d'entités introuvable : {jsonl_path}. L'enrichissement sera ignoré.")
        return {"persons": [], "places": [], "years": []}

    try:
        with jsonl_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"⚠️ Erreur de décodage JSON sur {jsonl_path}: {e}")
        return {"persons": [], "places": [], "years": []}

    entries = data.get("entries", [])
    if not entries:
        print(f"⚠️ Lexique {jsonl_path} est vide ou mal formaté (pas de clé 'entries').")
        return {"persons": [], "places": [], "years": []}

    # Simplification : on ne garde que le "surface" et on filtre par tag
    raw_persons: List[str] = []
    raw_places: List[str] = []
    raw_years: List[str] = []

    for entry in entries:
        surface = entry.get("surface", "").strip()
        tags = set(entry.get("tags", []))

        if not surface:
            continue

        if "person" in tags:
            raw_persons.append(surface)
        if "place" in tags or "place_adjective" in tags:
            raw_places.append(surface)
        if "year" in tags:
            raw_years.append(surface) # années comme chaînes pour l'instant
            
    # Nettoyage
    persons = _clean_lexicon_entries(raw_persons, min_len=3, drop_if_numeric=True)
    places = _clean_lexicon_entries(raw_places, min_len=3, drop_if_numeric=True)
    
    # Pour les années, on ne fait qu'une déduplication
    years = sorted(list(set(raw_years)))


    return {
        "persons": persons,
        "places": places,
        "years": years,
    }


def _compile_lexicon_patterns(lexicon: Dict[str, List[str]]) -> Dict[str, List[Tuple[str, re.Pattern]]]:
    """
    Compile le lexique en expressions régulières pour la recherche de mots entiers,
    pour chaque type d'entité.
    """
    patterns: Dict[str, List[Tuple[str, re.Pattern]]] = {}

    for entity_type in ["persons", "places", "years"]:
        entity_patterns: List[Tuple[str, re.Pattern]] = []
        for term in sorted(lexicon.get(entity_type, []), key=len, reverse=True):
            # Utilise \b pour matcher le mot entier
            # On escape les caractères spéciaux au cas où (ex: 'Saint-Étienne' ou 'd’Autun')
            # Le re.escape est vital ici
            pattern = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
            entity_patterns.append((term, pattern))
        patterns[entity_type] = entity_patterns

    return patterns


def extract_entities_from_text(
    text: str,
    lexicon_patterns: Dict[str, List[Tuple[str, re.Pattern]]],
) -> Dict[str, List[str]]:
    """
    Extrait les entités (persons, places, years) d'un bloc de texte
    en utilisant les expressions régulières compilées.
    """
    found_persons: List[str] = []
    found_places: List[str] = []
    found_years: List[str] = []

    # Le tri par longueur décroissante dans _compile_lexicon_patterns assure
    # que "Saint-Étienne" est matché avant "Étienne", ce qui est crucial.
    
    for label, pat in lexicon_patterns.get("persons", []):
        if pat.search(text):
            found_persons.append(label)

    for label, pat in lexicon_patterns.get("places", []):
        if pat.search(text):
            found_places.append(label)

    for label, pat in lexicon_patterns.get("years", []):
        # Pour les années, on est moins strict sur le mot entier car le texte
        # brut est plus variable. On laisse le \b pour la forme compilée
        # mais la stratégie est déjà intégrée dans la compilation.
        if pat.search(text):
            found_years.append(label)

    def _dedup(values: List[str]) -> List[str]:
        # Garder l'ordre d'apparition
        uniq: List[str] = []
        for v in values:
            if v not in uniq:
                uniq.append(v)
        return uniq

    return {
        "persons": _dedup(found_persons),
        "places": _dedup(found_places),
        "years": _dedup(found_years),
    }


def enrich_chunk_record_with_entities(
    record: Dict,
    lexicon_patterns: Dict[str, List[Tuple[str, re.Pattern]]]
) -> Dict:
    """
    Prend un record de chunk (JSONL) et ajoute/actualise :
      - "entities" (persons, places, years)
      - "year_min"
      - "year_max"
    """
    text = record.get("text", "") or ""
    entities = extract_entities_from_text(text, lexicon_patterns)

    years_int: List[int] = []
    for year_str in entities.get("years", []):
        try:
            year = int(year_str)
            # Ne considérer que les années "médiévales" (simplification)
            if 400 < year < 1800:
                 years_int.append(year)
        except ValueError:
            continue
            
    # Mise à jour du record
    record["entities"] = entities
    record["year_min"] = min(years_int) if years_int else None
    record["year_max"] = max(years_int) if years_int else None
    
    return record
