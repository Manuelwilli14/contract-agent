"""RAG avec citations : répond à une question à partir des 5 passages les plus proches.

Usage :
  uv run python src/rag.py "Which law governs this agreement?" --fichier "NOM.pdf"
  uv run python src/rag.py --test     # questions de data/questions_test.json + vérifications
"""

import argparse
import json
import re
import sys
import time

from langchain_core.messages import HumanMessage, SystemMessage

from ingest import RACINE, client_qdrant
from llm import llm
from retriever import rechercher

FICHIER_QUESTIONS = RACINE / "data" / "questions_test.json"
PHRASE_ABSENCE = "Je ne trouve pas cette information dans le contrat."

# Un petit modèle (3B) suit mieux des règles courtes, un exemple, et un rappel en fin de message.
CONSIGNES = f"""Tu es un assistant qui analyse des contrats. Tu reçois des passages numérotés et une question.
Règles :
- Réponds toujours en français, en 1 à 3 phrases.
- Utilise uniquement les passages, jamais tes connaissances générales.
- Termine chaque phrase par le numéro du passage qui la justifie, entre crochets.
- Si aucun passage ne contient la réponse, écris seulement : « {PHRASE_ABSENCE} »

Exemple de réponse bien formée :
Le contrat est conclu pour une durée de deux ans [2]. Chaque partie peut le résilier avec un préavis de 30 jours [4]."""

RAPPEL = "Réponds en français et termine chaque phrase par le numéro du passage entre crochets, par exemple [1]."


def construire_message(question: str, passages: list[dict]) -> str:
    blocs = [
        f"[{n}] (page {p['page']} de {p['fichier']})\n{p['texte']}"
        for n, p in enumerate(passages, start=1)
    ]
    # La question est placée avant les passages (pour savoir quoi chercher) et répétée après.
    return (
        f"Question : {question}\n\nPassages du contrat :\n\n"
        + "\n\n".join(blocs)
        + f"\n\nQuestion : {question}\n{RAPPEL}"
    )


def citations(reponse: str, nb_passages: int) -> list[int]:
    """Numéros de passages cités dans la réponse ([2], [1, 3]…), en ignorant ceux qui n'existent pas."""
    numeros = set()
    for groupe in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", reponse):
        numeros.update(int(n) for n in groupe.split(","))
    return sorted(n for n in numeros if 1 <= n <= nb_passages)


def repondre(question: str, fichier: str | None = None, k: int = 5, fournisseur: str | None = None) -> dict:
    """Répond à la question à partir des k passages les plus proches (dans un contrat si `fichier`).

    Renvoie la réponse, les passages fournis au modèle (numérotés à partir de 1), les numéros
    effectivement cités et `trouve` (False si le modèle dit ne pas trouver l'information)."""
    passages = rechercher(question, k=k, fichier=fichier)
    reponse = llm(fournisseur).invoke(
        [SystemMessage(CONSIGNES), HumanMessage(construire_message(question, passages))]
    ).content.strip()
    return {
        "question": question,
        "reponse": reponse,
        "passages": passages,
        "citations": citations(reponse, len(passages)),
        "trouve": "je ne trouve pas" not in reponse.lower(),
    }


def afficher(resultat: dict) -> None:
    print(f"Q : {resultat['question']}")
    print(f"R : {resultat['reponse']}")
    for n in resultat["citations"]:
        p = resultat["passages"][n - 1]
        print(f"    [{n}] page {p['page']} — {p['fichier'][:60]}")


def tester() -> None:
    """Point de contrôle : chaque réponse cite au moins une page, la question hors sujet donne « je ne trouve pas »."""
    questions = json.loads(FICHIER_QUESTIONS.read_text(encoding="utf-8"))
    nb_ok = 0
    for i, q in enumerate(questions, start=1):
        debut = time.perf_counter()
        r = repondre(q["question"], fichier=q["fichier"])
        print(f"\n--- Question {i}/{len(questions)} ({time.perf_counter() - debut:.0f} s)")
        afficher(r)

        pages_citees = sorted({r["passages"][n - 1]["page"] for n in r["citations"]})
        if q["attendu"] is None:
            ok = not r["trouve"]
            verdict = "refus correct" if ok else "aurait dû répondre « je ne trouve pas »"
        else:
            ok = r["trouve"] and bool(r["citations"])
            verdict = f"pages citées {pages_citees}, attendues {q['pages']}" if ok else "aucune page citée"
            if ok and not set(pages_citees) & set(q["pages"]):
                verdict += " (attention : la bonne page n'est pas citée)"
        nb_ok += ok
        print(f"    {'OK' if ok else 'ÉCHEC'} : {verdict}")

    print(f"\nPoint de contrôle : {nb_ok}/{len(questions)} questions conformes")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question", nargs="?")
    parser.add_argument("--fichier", help="limiter la recherche à un contrat")
    parser.add_argument("--test", action="store_true", help="lancer les questions de test")
    args = parser.parse_args()

    if not (args.test or args.question):
        parser.error("donne une question ou --test")
    try:
        if args.test:
            tester()
        else:
            afficher(repondre(args.question, fichier=args.fichier))
    except ValueError as erreur:  # LLM mal configuré dans .env
        sys.exit(str(erreur))
    client_qdrant().close()


if __name__ == "__main__":
    main()
