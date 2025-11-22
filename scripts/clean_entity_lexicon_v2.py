#!/usr/bin/env python
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Any

# Stopwords et termes trop génériques qu'on ne veut PAS comme entités
STOPWORDS_COMMON = {
    "nord",
    "sud",
    "dit",
    "dei",
    "domini",
    "conventus",
    "comte",
    "duc",
    "roi",
    "abbé",
    "abbas",
    "episcopus",
    "dominus",
}

def clean_entries(entries: List[Any], min_len=3, drop_if_numeric=True) -> List[str]:
    """Nettoyage simple d'une liste d'entrées (strip, dédoublonnage, filtres)."""
    cleaned: List[str] = []
    seen: set[str] = set()

    for raw in entries:
        if raw is None:
            continue

        s = str(raw).strip()

        # enlève la pollution en début/fin
        s = re.sub(r'^[\s;,\-]+', '', s)
        s = re.sub(r'[\s;,\-]+$', '', s)
        s = s.strip()
        if not s:
            continue

        # enlève parenthèses fermantes
        s = s.replace(')', '').strip()

        if s.lower() in STOPWORDS_COMMON:
            continue

        # supprime les entrées purement numériques (elles vont dans 'years')
        if drop_if_numeric and re.fullmatch(r'\d+', s):
            continue
            
        # Filtre les entrées trop courtes
        if len(s) < min_len:
            continue

        if s.lower() not in seen:
            seen.add(s.lower())
            cleaned.append(s)

    return sorted(cleaned, key=len, reverse=True) # Tri par longueur pour la recherche RegEx


def main():
    base = Path("mes_documents_historiques")
    src = base / "entity_lexicon_v2.json"
    dst = base / "entity_lexicon_v2_clean.json"

    if not src.exists():
        print(f"❌ Fichier source introuvable : {src}")
        print("   Vérifiez que le fichier a été copié depuis l'ancien projet.")
        return

    print(f"📂 Chargement du lexique brut : {src}")
    data = json.load(src.open("r", encoding="utf-8"))

    raw_persons = data.get("persons", []) or []
    raw_places = data.get("places", []) or []
    raw_years = data.get("years", []) or []

    persons_clean = clean_entries(raw_persons, min_len=3, drop_if_numeric=True)
    places_clean = clean_entries(raw_places, min_len=3, drop_if_numeric=True)

    # les années on les garde telles quelles, en les normalisant juste en strings
    years_clean = [str(y).strip() for y in raw_years if str(y).strip()]
    years_clean = sorted(list(set(y for y in years_clean if re.fullmatch(r'\d{3,4}', y))))

    cleaned = {
        "persons": persons_clean,
        "places": places_clean,
        "years": years_clean,
    }

    print(f"   → {len(places_clean)} lieux, {len(persons_clean)} personnes, {len(years_clean)} années après nettoyage.")

    with dst.open("w", encoding="utf-8") as f:
        # Écriture avec indentation pour la lisibilité
        json.dump(cleaned, f, indent=2, ensure_ascii=False) 

    print(f"✅ Lexique nettoyé sauvegardé : {dst}")
    
if __name__ == "__main__":
    main()
