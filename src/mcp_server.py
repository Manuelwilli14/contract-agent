"""Serveur MCP : rend les outils de l'agent utilisables depuis un assistant compatible MCP.

Usage : uv run python src/mcp_server.py   (transport stdio, lancé par le client MCP)

Exemple de configuration d'un client MCP (Claude Desktop, par exemple) :
  "contract-agent": {"command": "uv", "args": ["run", "--directory", "CHEMIN/contract-agent",
                                              "python", "src/mcp_server.py"]}
Le serveur garde l'index Qdrant ouvert : ne pas lancer l'interface Gradio en même temps.
"""

import json

from mcp.server.mcpserver import MCPServer

from ingest import client_qdrant
from retriever import lister_contrats, rechercher
from tools import calculer_echeance as outil_echeance
from tools import extraire, formater_passages

serveur = MCPServer("contract-agent")


@serveur.tool()
def contrats_indexes() -> list[str]:
    """Noms des contrats indexés, à passer en paramètre `fichier` des autres outils."""
    return lister_contrats()


@serveur.tool()
def rechercher_clause(fichier: str, requete: str) -> str:
    """Cherche dans un contrat les 5 passages les plus pertinents pour la requête.
    Renvoie le texte de chaque passage avec sa page. Écrire la requête dans la langue du contrat."""
    return formater_passages(rechercher(requete, k=5, fichier=fichier))


@serveur.tool()
def extraire_obligations(fichier: str, sujet: str = "") -> str:
    """Liste les obligations et les droits de chaque partie, en JSON (partie, type, description,
    echeance, montant, page). sujet (facultatif) : thème à cibler, par exemple « payment »."""
    liste = extraire(fichier, sujet)
    return json.dumps([o.model_dump() for o in liste.obligations], ensure_ascii=False)


@serveur.tool()
def calculer_echeance(date: str, delai: str) -> str:
    """Calcule une date limite. date : AAAA-MM-JJ. delai : « 30 jours », « 5 jours ouvrés »,
    « 2 mois », « 1 an » ; ajouter « avant » pour remonter dans le temps."""
    return outil_echeance.invoke({"date": date, "delai": delai})


if __name__ == "__main__":
    try:
        serveur.run()
    finally:
        if client_qdrant.cache_info().currsize:  # index ouvert par un outil : on le ferme proprement
            client_qdrant().close()
