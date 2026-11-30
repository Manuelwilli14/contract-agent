"""Ingestion des contrats : lecture des PDF, découpage en morceaux, indexation dans Qdrant.

Usage : uv run python src/ingest.py
Reconstruit entièrement la collection à partir des PDF de data/raw/.
"""

import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import pymupdf
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from qdrant_client import QdrantClient, models

load_dotenv()

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_PDF = RACINE / "data" / "raw"
DOSSIER_QDRANT = RACINE / "qdrant_db"
COLLECTION = "contrats"

TAILLE_MIN = 800
TAILLE_MAX = 1000
CHEVAUCHEMENT = 150

# Changer de modèle impose de relancer l'ingestion.
# nomic-embed-text attend un préfixe qui indique le rôle du texte.
MODELE_EMBEDDING = "nomic-embed-text"
PREFIXE_PASSAGE = "search_document: "
PREFIXE_REQUETE = "search_query: "


@lru_cache
def client_qdrant() -> QdrantClient:
    # En mode local, un seul client peut ouvrir le dossier à la fois : on le partage.
    return QdrantClient(path=str(DOSSIER_QDRANT))


@lru_cache
def modele_embedding() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=MODELE_EMBEDDING,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )


def embed_passages(textes: list[str]) -> list[list[float]]:
    return modele_embedding().embed_documents([PREFIXE_PASSAGE + t for t in textes])


def embed_requete(texte: str) -> list[float]:
    return modele_embedding().embed_query(PREFIXE_REQUETE + texte)


def nettoyer(texte: str) -> str:
    texte = re.sub(r"\.{4,}", " ", texte)  # pointillés des sommaires
    return " ".join(texte.split())


def decouper(texte: str) -> list[str]:
    """Découpe en passages de TAILLE_MIN à TAILLE_MAX caractères (le dernier peut être plus court),
    en coupant de préférence après une fin de phrase, sinon entre deux mots."""
    passages = []
    debut = 0
    while True:
        fin = min(debut + TAILLE_MAX, len(texte))
        if fin < len(texte):
            zone = texte[debut + TAILLE_MIN : fin]
            coupe = max(zone.rfind(". "), zone.rfind("; "), zone.rfind(": "))
            if coupe != -1:
                fin = debut + TAILLE_MIN + coupe + 1
            elif (espace := zone.rfind(" ")) != -1:
                fin = debut + TAILLE_MIN + espace
        passages.append(texte[debut:fin].strip())
        if fin >= len(texte):
            return passages
        # Le passage suivant reprend les ~150 derniers caractères, sans couper un mot.
        debut = fin - CHEVAUCHEMENT
        espace = texte.find(" ", debut, fin)
        if espace != -1:
            debut = espace + 1


def lire_pdf(chemin: Path) -> list[dict]:
    """Renvoie les passages d'un PDF avec leurs métadonnées.
    Un passage ne chevauche jamais deux pages, pour que la page citée soit exacte."""
    passages = []
    with pymupdf.open(chemin) as doc:
        for num_page, page in enumerate(doc, start=1):
            texte = nettoyer(page.get_text())
            if not texte:
                continue
            for morceau in decouper(texte):
                passages.append(
                    {
                        "fichier": chemin.name,
                        "dossier": chemin.parent.name,  # develop, evaluation ou demo
                        "page": num_page,
                        "passage": len(passages) + 1,
                        "texte": morceau,
                    }
                )
    return passages


def indexer(passages: list[dict], taille_lot: int = 64) -> None:
    client = client_qdrant()
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)

    for debut in range(0, len(passages), taille_lot):
        lot = passages[debut : debut + taille_lot]
        vecteurs = embed_passages([p["texte"] for p in lot])
        if debut == 0:
            client.create_collection(
                COLLECTION,
                vectors_config=models.VectorParams(size=len(vecteurs[0]), distance=models.Distance.COSINE),
            )
        client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(id=debut + i, vector=v, payload=p)
                for i, (v, p) in enumerate(zip(vecteurs, lot))
            ],
        )
        print(f"  embeddings : {min(debut + taille_lot, len(passages))}/{len(passages)}", end="\r")
    print()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    pdfs = sorted(DOSSIER_PDF.rglob("*.pdf"))
    if not pdfs:
        sys.exit(f"Aucun PDF trouvé dans {DOSSIER_PDF}")

    passages = []
    for chemin in pdfs:
        du_fichier = lire_pdf(chemin)
        if not du_fichier:
            print(f"  ATTENTION : aucun texte dans {chemin.name} (PDF scanné ? il faudrait de l'OCR)")
        print(f"  {chemin.parent.name:<10} {len(du_fichier):>4} passages  {chemin.name[:70]}")
        passages.extend(du_fichier)

    print(f"{len(passages)} passages issus de {len(pdfs)} PDF. Calcul des embeddings…")
    indexer(passages)
    client_qdrant().close()
    print(f"Collection « {COLLECTION} » enregistrée dans {DOSSIER_QDRANT}")


if __name__ == "__main__":
    main()
