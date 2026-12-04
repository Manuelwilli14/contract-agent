"""Construction de l'agent (LangGraph + LLM local ou API).

Usage :
  uv run python src/agent.py --fichier "NOM.pdf"                  # question du point de contrôle
  uv run python src/agent.py "Quelle est la durée du contrat ?" --fichier "NOM.pdf"
"""

import argparse
import json
import re
import sys
import time
from collections.abc import Iterator

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from ingest import client_qdrant
from llm import llm
from retriever import langue_du_contrat
from tools import creer_outils

QUESTION_CONTROLE = "Quelles sont mes obligations de paiement et leurs échéances ?"

MESSAGE_SYSTEME = "Tu es un assistant juridique. Tu cites toujours tes sources. Tu n'inventes jamais une clause."


def creer_agent(fichier: str, fournisseur: str | None = None) -> CompiledStateGraph:
    """Agent qui répond aux questions sur un contrat, avec trois outils. Lève ValueError si le
    contrat n'est pas indexé ou si le fournisseur de LLM est mal configuré."""
    langue = langue_du_contrat(fichier)
    consignes = f"""{MESSAGE_SYSTEME}

Contrat analysé : {fichier} (rédigé en {langue}). Écris les requêtes des outils en {langue}.

Choisis les outils selon la question :
- Question sur un point précis (durée, résiliation, suspension, loi applicable…) : appelle
  rechercher_clause, puis réponds en 1 à 3 phrases.
- Question sur des obligations, des droits ou des paiements : appelle extraire_obligations avec
  un sujet (par exemple « payment »), puis rechercher_clause pour vérifier délais et montants.
- Date limite : appelle calculer_echeance, ne calcule jamais une date toi-même.
Appuie-toi uniquement sur les résultats des outils. S'ils ne contiennent pas l'information, dis-le.

Réponds en français et donne la page de chaque information.
Si la question porte sur des obligations, des droits ou des paiements, commence directement par un
tableau de ce format :
| Partie | Obligation | Échéance | Montant | Page |
|---|---|---|---|---|
Pour toute autre question, réponds en phrases, sans tableau, et termine chaque phrase par sa page
entre parenthèses. Exemple : « Le contrat peut être résilié avec un préavis de 30 jours (page 4). »"""
    return create_agent(llm(fournisseur), creer_outils(fichier, fournisseur), system_prompt=consignes)


def deroulement(agent: CompiledStateGraph, messages: list[BaseMessage]) -> Iterator[dict]:
    """Fait tourner l'agent et produit un événement par étape, au fur et à mesure :
    {"type": "appel" | "resultat" | "reponse", "secondes": ..., ...}.
    Utilisé par la console (interroger) et par l'interface Gradio."""
    debut = time.perf_counter()
    etapes = agent.stream({"messages": messages}, stream_mode="updates", config={"recursion_limit": 12})
    for etape in etapes:
        for mise_a_jour in etape.values():
            for message in (mise_a_jour or {}).get("messages", []):
                secondes = time.perf_counter() - debut
                if isinstance(message, AIMessage) and message.tool_calls:
                    for appel in message.tool_calls:
                        yield {"type": "appel", "id": appel["id"], "outil": appel["name"],
                               "arguments": appel["args"], "secondes": secondes}
                elif isinstance(message, ToolMessage):
                    yield {"type": "resultat", "id": message.tool_call_id, "outil": message.name,
                           "contenu": str(message.content), "secondes": secondes}
                elif isinstance(message, AIMessage):
                    yield {"type": "reponse", "contenu": str(message.content), "secondes": secondes}


def interroger(agent: CompiledStateGraph, question: str) -> tuple[str, list[str]]:
    """Pose la question en affichant chaque appel d'outil. Renvoie la réponse et les outils appelés."""
    reponse, appels = "", []
    for evenement in deroulement(agent, [HumanMessage(question)]):
        horodatage = f"[{evenement['secondes']:5.0f} s]"
        if evenement["type"] == "appel":
            appels.append(evenement["outil"])
            arguments = json.dumps(evenement["arguments"], ensure_ascii=False)
            print(f"{horodatage} → {evenement['outil']}({arguments})")
        elif evenement["type"] == "resultat":
            apercu = " ".join(evenement["contenu"].split())[:160]
            print(f"{horodatage} ← {evenement['outil']} : {apercu}…")
        else:
            reponse = evenement["contenu"]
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
