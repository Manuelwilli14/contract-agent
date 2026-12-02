"""Construction de l'agent (LangGraph + LLM choisi dans .env).

Usage :
  uv run python src/agent.py --fichier "NOM.pdf"                  # question du point de contrôle
  uv run python src/agent.py "Quelle est la durée du contrat ?" --fichier "NOM.pdf"
"""

import argparse
import json
import re
import sys
import time

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from ingest import client_qdrant
from llm import llm
from retriever import langue_du_contrat
from tools import creer_outils

QUESTION_CONTROLE = "Quelles sont mes obligations de paiement et leurs échéances ?"

MESSAGE_SYSTEME = "Tu es un assistant juridique. Tu cites toujours tes sources. Tu n'inventes jamais une clause."


def creer_agent(fichier: str) -> CompiledStateGraph:
    """Agent qui répond aux questions sur un contrat, avec trois outils. Lève ValueError si le
    contrat n'est pas indexé."""
    langue = langue_du_contrat(fichier)
    consignes = f"""{MESSAGE_SYSTEME}

Contrat analysé : {fichier} (rédigé en {langue}). Écris les requêtes des outils en {langue}.

Méthode :
1. Pour des obligations ou des droits, appelle extraire_obligations avec un sujet (par exemple « payment »).
2. Pour vérifier un délai, une date ou un montant, appelle rechercher_clause.
3. Pour une date limite, appelle calculer_echeance : ne calcule jamais une date toi-même.
4. Appuie-toi uniquement sur les résultats des outils.

Réponds en français et donne la page de chaque information.
Quand tu listes plusieurs obligations ou droits, commence directement par un tableau de ce format :
| Partie | Obligation | Échéance | Montant | Page |
|---|---|---|---|---|"""
    return create_agent(llm(), creer_outils(fichier), system_prompt=consignes)


def interroger(agent: CompiledStateGraph, question: str) -> tuple[str, list[str]]:
    """Pose la question en affichant chaque appel d'outil. Renvoie la réponse et les outils appelés."""
    debut = time.perf_counter()
    reponse, appels = "", []
    etapes = agent.stream(
        {"messages": [HumanMessage(question)]}, stream_mode="updates", config={"recursion_limit": 12}
    )
    for etape in etapes:
        for mise_a_jour in etape.values():
            for message in (mise_a_jour or {}).get("messages", []):
                horodatage = f"[{time.perf_counter() - debut:5.0f} s]"
                if isinstance(message, AIMessage) and message.tool_calls:
                    for appel in message.tool_calls:
                        appels.append(appel["name"])
                        arguments = json.dumps(appel["args"], ensure_ascii=False)
                        print(f"{horodatage} → {appel['name']}({arguments})")
                elif isinstance(message, ToolMessage):
                    apercu = " ".join(str(message.content).split())[:160]
                    print(f"{horodatage} ← {message.name} : {apercu}…")
                elif isinstance(message, AIMessage):
                    reponse = str(message.content)
                    print(f"{horodatage} ✓ réponse finale")
    return reponse, appels


def verifier_controle(reponse: str, appels: list[str]) -> None:
    """Point de contrôle : au moins deux appels d'outils et un tableau avec les pages."""
    tableau = re.search(r"^\s*\|.*\|\s*$\n^\s*\|[\s:|-]+\|\s*$", reponse, re.MULTILINE)
    colonne_page = re.search(r"^\s*\|.*\bpages?\b.*\|", reponse, re.MULTILINE | re.IGNORECASE)
    criteres = {
        f"au moins deux appels d'outils ({len(appels)} : {', '.join(appels) or 'aucun'})": len(appels) >= 2,
        "un tableau Markdown": bool(tableau),
        "une colonne Page dans le tableau": bool(colonne_page),
    }
    print("\nPoint de contrôle :")
    for critere, ok in criteres.items():
        print(f"  {'OK   ' if ok else 'ÉCHEC'} {critere}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question", nargs="?", default=QUESTION_CONTROLE)
    parser.add_argument("--fichier", required=True, help="contrat à analyser (nom du PDF indexé)")
    args = parser.parse_args()

    try:
        agent = creer_agent(args.fichier)
    except ValueError as erreur:
        sys.exit(str(erreur))
    print(f"Q : {args.question}\n")
    reponse, appels = interroger(agent, args.question)
    print(f"\n{reponse}")
    if args.question == QUESTION_CONTROLE:
        verifier_controle(reponse, appels)
    client_qdrant().close()


if __name__ == "__main__":
    main()
