"""Interface web Gradio pour interroger l'agent.

Usage : uv run python src/app.py   puis ouvrir http://127.0.0.1:7860
L'interface garde l'index Qdrant ouvert : ne pas lancer ingest.py en même temps.
"""

import atexit
import json
import re
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

from agent import creer_agent, deroulement
from ingest import DOSSIER_ENVOIS, ajouter_pdf, client_qdrant
from llm import FOURNISSEURS, fournisseur_par_defaut
from retriever import lister_contrats
from tools import extraire

# Ollama sur processeur et Qdrant en mode local ne supportent qu'un travail à la fois :
# l'indexation, la discussion et l'extraction partagent donc une seule file d'attente.
FILE_ATTENTE = "travail"
MESSAGES_MEMORISES = 4  # questions et réponses précédentes renvoyées à l'agent (2 échanges)
COLONNES = {
    "partie": "Partie", "type": "Type", "description": "Description",
    "echeance": "Échéance", "montant": "Montant", "page": "Page",
}
DOSSIER_EXPORTS = Path(tempfile.gettempdir()) / "contract-agent"


@lru_cache(maxsize=8)
def agent_pour(contrat: str, fournisseur: str) -> CompiledStateGraph:
    return creer_agent(contrat, fournisseur)


# --- Envoi d'un PDF ------------------------------------------------------------------------------


def indexer_envoi(chemin_temporaire: str | None, progress=gr.Progress()):
    if not chemin_temporaire:
        return gr.update(), gr.update()
    nom = Path(chemin_temporaire).name
    DOSSIER_ENVOIS.mkdir(parents=True, exist_ok=True)
    destination = DOSSIER_ENVOIS / nom
    shutil.copyfile(chemin_temporaire, destination)

    progress(0, desc="Lecture du PDF…")
    try:
        nb = ajouter_pdf(destination, lambda faits, total: progress(faits / total, desc=f"Embeddings {faits}/{total}"))
    except Exception as erreur:  # PDF illisible, sans texte, Ollama arrêté…
        destination.unlink(missing_ok=True)
        raise gr.Error(f"Indexation impossible : {erreur}")
    return f"✅ **{nom}** indexé : {nb} passages.", gr.Dropdown(choices=lister_contrats(), value=nom)


# --- Discussion ----------------------------------------------------------------------------------


def texte(message: dict) -> str:
    """Texte d'un message Gradio (le contenu est soit une chaîne, soit une liste de morceaux)."""
    contenu = message.get("content")
    if isinstance(contenu, str):
        return contenu
    return " ".join(m.get("text", "") for m in contenu or [] if isinstance(m, dict))


def memoire(historique: list[dict]) -> list[BaseMessage]:
    """Derniers échanges (questions et réponses finales, sans la trace des outils) pour l'agent."""
    echanges = [m for m in historique if not m.get("metadata")][-MESSAGES_MEMORISES:]
    return [HumanMessage(texte(m)) if m["role"] == "user" else AIMessage(texte(m)) for m in echanges]


def discuter(question: str, historique: list[dict], contrat: str | None, fournisseur: str):
    question = question.strip()
    if not question:
        yield historique, ""
        return
    if not contrat:
        raise gr.Error("Choisis d'abord un contrat, ou envoie un PDF.")

    messages = memoire(historique) + [HumanMessage(question)]
    historique = historique + [{"role": "user", "content": question}]
    yield historique, ""
    try:
        agent = agent_pour(contrat, fournisseur)
    except ValueError as erreur:  # fournisseur mal configuré
        historique.append({"role": "assistant", "content": f"⚠️ {erreur}"})
        yield historique, ""
        return

    appels = {}  # identifiant de l'appel → (position dans l'historique, seconde du début)
    try:
        for evenement in deroulement(agent, messages):
            if evenement["type"] == "appel":
                arguments = json.dumps(evenement["arguments"], ensure_ascii=False)
                appels[evenement["id"]] = (len(historique), evenement["secondes"])
                historique.append({
                    "role": "assistant",
                    "content": f"Arguments : `{arguments}`",
                    "metadata": {"title": f"🛠️ {evenement['outil']}", "status": "pending"},
                })
            elif evenement["type"] == "resultat" and evenement["id"] in appels:
                position, debut = appels[evenement["id"]]
                trace = historique[position]
                trace["content"] += f"\n\nRésultat :\n```\n{evenement['contenu'][:1500]}\n```"
                trace["metadata"] = {**trace["metadata"], "status": "done",
                                     "duration": evenement["secondes"] - debut}
            elif evenement["type"] == "reponse":
                historique.append({"role": "assistant", "content": evenement["contenu"]})
            yield historique, ""
    except Exception as erreur:  # Ollama arrêté, limite d'étapes atteinte…
        historique.append({"role": "assistant", "content": f"⚠️ Erreur pendant l'analyse : {erreur}"})
        yield historique, ""


# --- Obligations ---------------------------------------------------------------------------------


def extraire_tableau(contrat: str | None, sujet: str, fournisseur: str, progress=gr.Progress()):
    if not contrat:
        raise gr.Error("Choisis d'abord un contrat.")
    progress(0, desc="Extraction en cours (1 à 2 min avec le modèle local)…")
    try:
        liste = extraire(contrat, sujet.strip(), fournisseur=fournisseur)
    except (ValidationError, OutputParserException):  # avant ValueError, dont ValidationError hérite
        raise gr.Error("La sortie du modèle n'est pas conforme au schéma Obligation. Réessaie ou précise un sujet.")
    except ValueError as erreur:  # fournisseur mal configuré
        raise gr.Error(str(erreur))

    tableau = pd.DataFrame([o.model_dump() for o in liste.obligations], columns=list(COLONNES))
    tableau = tableau.rename(columns=COLONNES)
    if tableau.empty:
        gr.Warning("Aucune obligation trouvée. Essaie un autre sujet.")
        return tableau, gr.DownloadButton(visible=False)

    DOSSIER_EXPORTS.mkdir(exist_ok=True)
    chemin = DOSSIER_EXPORTS / f"obligations_{re.sub(r'[^\w-]+', '_', Path(contrat).stem)[:80]}.csv"
    # Point-virgule et BOM UTF-8 : le fichier s'ouvre directement dans un Excel français.
    tableau.to_csv(chemin, index=False, sep=";", encoding="utf-8-sig")
    return tableau, gr.DownloadButton(value=str(chemin), visible=True)


# --- Interface -----------------------------------------------------------------------------------


def construire_interface() -> gr.Blocks:
    contrats = lister_contrats()
    with gr.Blocks(title="Agent d'analyse de contrats", analytics_enabled=False) as demo:
        gr.Markdown(
            "# Agent d'analyse de contrats\n"
            "Choisis un contrat et pose tes questions : l'agent cherche dans le texte et cite les pages."
        )
        with gr.Row():
            contrat = gr.Dropdown(contrats, value=None, label="Contrat analysé", scale=3)
            fournisseur = gr.Radio(
                [(libelle, cle) for cle, libelle in FOURNISSEURS.items()],
                value=fournisseur_par_defaut(), label="Modèle", scale=1,
            )
        with gr.Accordion("Ajouter un contrat (PDF)", open=not contrats):
            envoi = gr.File(label="PDF à indexer", file_types=[".pdf"], type="filepath")
            statut = gr.Markdown()

        with gr.Tab("Discussion"):
            chat = gr.Chatbot(label="Discussion", height=520)
            with gr.Row():
                question = gr.Textbox(
                    placeholder="Ex. : Quelles sont mes obligations de paiement et leurs échéances ?",
                    show_label=False, scale=5,
                )
                envoyer = gr.Button("Envoyer", variant="primary", scale=1)
            effacer = gr.Button("Effacer la discussion", size="sm")

        with gr.Tab("Obligations"):
            gr.Markdown(
                "Liste les obligations et les droits de chaque partie. Le sujet cible l'extraction "
                "(en anglais pour un contrat anglais) : *payment*, *termination*, *confidentiality*…"
            )
            with gr.Row():
                sujet = gr.Textbox(label="Sujet (facultatif)", placeholder="payment", scale=4)
                extraire_bouton = gr.Button("Extraire les obligations", variant="primary", scale=1)
            tableau = gr.Dataframe(headers=list(COLONNES.values()), interactive=False, wrap=True)
            export = gr.DownloadButton("Exporter en CSV", visible=False)

        envoi.upload(indexer_envoi, inputs=envoi, outputs=[statut, contrat],
                     concurrency_id=FILE_ATTENTE, api_name="indexer")
        gr.on([question.submit, envoyer.click], discuter,
              inputs=[question, chat, contrat, fournisseur], outputs=[chat, question],
              concurrency_id=FILE_ATTENTE, api_name="discuter")
        effacer.click(lambda: ([], ""), outputs=[chat, question], api_name=False)
        extraire_bouton.click(extraire_tableau, inputs=[contrat, sujet, fournisseur],
                              outputs=[tableau, export], concurrency_id=FILE_ATTENTE, api_name="extraire")
        # Changer de contrat repart de zéro : l'agent et le tableau sont propres à un contrat.
        contrat.change(lambda: ([], None, gr.DownloadButton(visible=False)),
                       outputs=[chat, tableau, export], api_name=False)
    return demo


def main() -> None:
    demo = construire_interface()
    atexit.register(client_qdrant().close)
    demo.queue(default_concurrency_limit=1).launch()


if __name__ == "__main__":
    main()
