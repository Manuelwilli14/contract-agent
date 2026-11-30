"""Recherche des passages de contrats les plus pertinents dans Qdrant.

Usage : uv run python src/retriever.py "termination" [--fichier NOM.pdf] [-k 5]
"""

import argparse
import sys

from qdrant_client import models

from ingest import COLLECTION, client_qdrant, embed_requete


def rechercher(requete: str, k: int = 5, fichier: str | None = None) -> list[dict]:
    """Renvoie les k passages les plus proches de la requête, du plus pertinent au moins pertinent.
    Chaque résultat contient fichier, dossier, page, passage, texte et score (similarité cosinus)."""
    filtre = None
    if fichier:
        filtre = models.Filter(
            must=[models.FieldCondition(key="fichier", match=models.MatchValue(value=fichier))]
        )
    resultats = client_qdrant().query_points(
        COLLECTION,
        query=embed_requete(requete),
        query_filter=filtre,
        limit=k,
        with_payload=True,
    )
    return [{**point.payload, "score": point.score} for point in resultats.points]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("requete")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--fichier", help="limiter la recherche à un contrat")
    args = parser.parse_args()

    for rang, r in enumerate(rechercher(args.requete, args.k, args.fichier), start=1):
        print(f"{rang}. [{r['score']:.3f}] {r['fichier'][:60]} — page {r['page']}, passage {r['passage']}")
        print(f"   {r['texte'][:300]}…\n")
    client_qdrant().close()


if __name__ == "__main__":
    main()
