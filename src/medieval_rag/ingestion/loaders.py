from pathlib import Path
from typing import Dict, List, Iterator
import PyPDF2


def list_pdf_documents(local_pdf_dir: Path, gallica_pdf_dir: Path) -> List[Dict]:
    """
    Liste les PDFs à traiter (local + Gallica), en parcourant récursivement
    les sous-dossiers (articles, theses, cartulaires, lexiques, etc.).
    """
    documents = []

    if local_pdf_dir.exists():
        # Parcours récursif : tous les .pdf dans local_pdf_dir et ses sous-dossiers
        for pdf_path in sorted(local_pdf_dir.rglob("*.pdf")):
            documents.append(
                {
                    "doc_id": pdf_path.stem,
                    "title": pdf_path.stem,
                    "source": "local",
                    "ark": None,
                    "path": pdf_path,
                }
            )

    if gallica_pdf_dir.exists():
        for pdf_path in sorted(gallica_pdf_dir.rglob("*.pdf")):
            # Vérifier l'ARK pour les documents Gallica (si besoin)
            ark = None # Simplification: on ne s'occupe pas de l'ARK pour l'instant
            documents.append(
                {
                    "doc_id": pdf_path.stem,
                    "title": pdf_path.stem,
                    "source": "gallica",
                    "ark": ark,
                    "path": pdf_path,
                }
            )

    return documents


def extract_pdf_text_by_page(pdf_path: Path) -> List[str]:
    """
    Extrait le texte d'un PDF, page par page.
    """
    pages_text: List[str] = []
    try:
        with pdf_path.open("rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                try:
                    text = page.extract_text() or ""
                except Exception:
                    text = ""
                pages_text.append(text)
    except Exception as e:
        print(f"⚠️ Erreur de lecture/parsing du PDF {pdf_path}: {e}")
        return []
        
    return pages_text


def iter_documents(local_pdf_dir: Path, gallica_pdf_dir: Path) -> Iterator[Dict]:
    """
    Génère les documents un à un, en extrayant le texte de chaque PDF.
    
    Yields:
      {
        "doc_id": ...,
        "title": ...,
        "source": ...,
        "ark": ...,
        "pages_text": [...],
      }
    """
    docs = list_pdf_documents(local_pdf_dir, gallica_pdf_dir)
    print(f"   → {len(docs)} documents PDF détectés.")
    
    for doc_meta in docs:
        pdf_path = doc_meta["path"]
        pages_text = extract_pdf_text_by_page(pdf_path)
        
        if not pages_text:
            print(f"   ⚠️ PDF ignoré : {doc_meta['doc_id']} (impossible d'extraire le texte)")
            continue

        doc_meta["pages_text"] = pages_text
        # Nettoyage : on enlève la clé 'path' car elle n'est pas sérialisable
        del doc_meta["path"] 
        yield doc_meta
