#!/usr/bin/env python
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Any, List, Set, Optional


def detect_tags(surface: str, in_places: bool, in_persons: bool) -> List[str]:
    """
    Heuristiques simples pour attribuer des tags à partir de la forme
    et du fait qu'elle est présente dans places/persons.
    """
    tags: Set[str] = set()
    s = surface.strip()
    s_norm = s.lower()

    # Base : provenance v2
    if in_places:
        tags.add("place")
    if in_persons:
        tags.add("person")

    # Adjectifs toponymiques latins (très grossier mais utile)
    if s_norm.endswith("ensis") or s_norm.endswith("ense"):
        tags.add("place_adjective")

    # Probables toponymiques (de, d', du...)
    if re.match(r"^(de|d’|d'|du|des)\s+", s_norm):
        tags.add("toponymic")

    # Termes de fonction / titre connus
    ROLE_TERMS = {
        "abbas", "abbatis", "abbatissa", "abbatia",
        "episcopus", "episcopi", "episcopo",
        "presbyter", "presbyteri",
        "archidiaconus", "archidiaconi",
        "comes", "comitis",
        "dux", "ducis",
        "rex", "regis",
        "dominus", "domini",
    }
    if s_norm in ROLE_TERMS or any(term in s_norm for term in ["archiepiscop", "cardinal"]):
        tags.add("role_term")
    
    # Exclure les entrées trop courtes ou non significatives
    if len(s) < 3 or re.fullmatch(r"^\w$", s) or s_norm in {"saint", "sainte", "san", "santa", "von", "de", "le", "la"}:
        tags.add("exclude")

    # Exclure les dates (normalement déjà filtrées par v2_clean)
    if re.fullmatch(r'\d{3,4}', s):
        tags.add("exclude")

    # Si l'entrée est à la fois lieu ET personne, on l'ajoute à "ambiguous"
    if tags & {"place", "person"}:
        tags.add("ambiguous")


    return sorted(list(tags))


def main() -> None:
    base_path = Path("mes_documents_historiques")
    v2_path = base_path / "entity_lexicon_v2_clean.json"
    v3_path = base_path / "entity_lexicon_v3.json"

    if not v2_path.exists():
        print(f"❌ Fichier source nettoyé introuvable : {v2_path}")
        print("   Veuillez d'abord exécuter le script de nettoyage (clean_entity_lexicon_v2.py).")
        return

    print(f"📂 Chargement du lexique v2 nettoyé : {v2_path}")
    
    try:
        with v2_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"❌ Le fichier {v2_path} n'est pas un JSON valide : {e}")
        return

    places: List[str] = data.get("places", [])
    persons: List[str] = data.get("persons", [])
    years: List[str] = data.get("years", [])

    print(f"   → {len(places)} lieux, {len(persons)} personnes, {len(years)} années (v2_clean)")

    set_places = set(places)
    set_persons = set(persons)

    # Union de toutes les formes (on ignore 'years' qui n'est pas dans le format v3 'entries')
    all_surfaces = sorted(set_places | set_persons)

    entries: List[Dict[str, Any]] = []
    for surface in tqdm(all_surfaces, desc="Conversion en V3"):
        in_places = surface in set_places
        in_persons = surface in set_persons
        tags = detect_tags(surface, in_places, in_persons)

        sources: List[str] = []
        if in_places:
            sources.append("v2:places")
        if in_persons:
            sources.append("v2:persons")

        entry = {
            "surface": surface,
            "tags": tags,
            "sources": sources,
        }
        entries.append(entry)

    v3_data = {
        "schema_version": 3,
        "entries": entries,
    }

    with v3_path.open("w", encoding="utf-8") as f:
        json.dump(v3_data, f, indent=2, ensure_ascii=False)
        
    print(f"✅ Lexique v3 sauvegardé : {v3_path} ({len(entries)} entrées)")
    
if __name__ == "__main__":
    from tqdm import tqdm
    main()
