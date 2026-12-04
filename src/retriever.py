"""Recherche des passages de contrats les plus pertinents dans Qdrant.

Usage : uv run python src/retriever.py "termination" [--fichier NOM.pdf] [-k 5]
"""

import argparse
import sys

from ingest import COLLECTION, client_qdrant, embed_requete, filtre_fichier


def lister_contrats() -> list[str]:
    """Noms des PDF présents dans l'index, triés."""
    client = client_qdrant()
    if not client.collection_exists(COLLECTION):
        return []
    noms, suite = set(), None
    while True:
        points, suite = client.scroll(
            COLLECTION, limit=1000, offset=suite, with_payload=["fichier"], with_vectors=False
        )
        noms.update(p.payload["fichier"] for p in points)
        if suite is None:
            return sorted(noms)


def rechercher(requete: str, k: int = 5, fichier: str | None = None) -> list[dict]:
    """Renvoie les k passages les plus proches de la requête, du plus pertinent au moins pertinent.
    Chaque résultat contient fichier, dossier, page, passage, texte et score (similarité cosinus)."""
    resultats = client_qdrant().query_points(
        COLLECTION,
        query=embed_requete(requete),
        query_filter=filtre_fichier(fichier),
        limit=k,
        with_payload=True,
    )
    return [{**point.payload, "score": point.score} for point in resultats.points]


def langue_du_contrat(fichier: str) -> str:
    """« anglais » ou « français », en comptant les mots courants de quelques passages du contrat.
    Lève ValueError si le contrat n'est pas dans l'index."""
    points, _ = client_qdrant().scroll(
        COLLECTION, scroll_filter=filtre_fichier(fichier), limit=5, with_payload=True
    )
    if not points:
        raise ValueError(f"Contrat absent de l'index : {fichier}")
    mots = " ".join(p.payload["texte"] for p in points).lower().split()
    francais = sum(mots.count(m) for m in ("le", "la", "les", "des", "du", "et", "est"))
    anglais = sum(mots.count(m) for m in ("the", "and", "of", "shall", "is", "to"))
    return "français" if francais > anglais else "anglais"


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
