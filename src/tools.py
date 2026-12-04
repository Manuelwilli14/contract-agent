"""Outils mis à disposition de l'agent.

rechercher_clause et extraire_obligations travaillent sur un seul contrat, choisi à la création
de l'agent : on les fabrique donc pour un fichier donné avec creer_outils(fichier).
"""

import json
import re
from datetime import date, timedelta
from typing import Literal

from dateutil import parser as parser_dates
from dateutil.relativedelta import relativedelta
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field, ValidationError

from llm import llm
from retriever import rechercher


class Obligation(BaseModel):
    partie: str = Field(description="qui est concerné")
    type: Literal["obligation", "droit"]
    description: str
    echeance: str | None = Field(default=None, description="date ou délai, si mentionné")
    montant: str | None = Field(default=None, description="montant, si mentionné")
    page: int = Field(description="page source")


class ListeObligations(BaseModel):
    obligations: list[Obligation]


# Un modèle 3B laisse les champs facultatifs à null si on ne lui montre pas un exemple rempli.
CONSIGNES_EXTRACTION = """Extrais des passages ci-dessous les obligations et les droits de chaque partie du contrat.
Pour chacun, donne :
- partie : la partie concernée, avec le nom utilisé dans le contrat ;
- type : "obligation" (ce que la partie doit faire) ou "droit" (ce qu'elle peut faire) ;
- description : une phrase courte, en français ;
- echeance : le délai ou la date écrits dans le passage (« within 30 days », « on the first day of each month »…), null seulement s'il n'y en a aucun ;
- montant : le montant ou le pourcentage écrit dans le passage (« $2,000 », « 10% »…), null seulement s'il n'y en a aucun ;
- page : le numéro N de l'en-tête [page N] du passage d'où vient l'information.
N'extrais que ce qui est écrit dans les passages. N'invente rien.

Exemple de passage :
[page 4]
The Distributor shall pay the Supplier a fee of $2,000 within thirty (30) days of each invoice.
Sortie attendue :
{"obligations": [{"partie": "Distributor", "type": "obligation", "description": "Payer au Supplier une redevance pour chaque facture.", "echeance": "within thirty (30) days of each invoice", "montant": "$2,000", "page": 4}]}"""


# --- calcul de dates, en Python pur -------------------------------------------------------------

_DELAI = re.compile(
    r"(\d+)\s*\)?\s*"
    r"(jours?\s+ouvr[ée]s|business\s+days?|jours?|days?|semaines?|weeks?|mois|months?|ans?|années?|years?)\b"
)


def lire_date(texte: str) -> date:
    texte = texte.strip()
    if texte.lower() in ("aujourd'hui", "today"):
        return date.today()
    try:
        return date.fromisoformat(texte)
    except ValueError:
        return parser_dates.parse(texte).date()  # formats anglais : « May 8, 2014 »


def ajouter_delai(depart: date, delai: str) -> date:
    """Ajoute (ou retranche, si le délai contient « avant » ou « before ») un délai comme
    « 30 jours », « thirty (30) days », « 5 jours ouvrés », « 2 mois », « 1 year »."""
    texte = delai.lower()
    trouve = _DELAI.search(texte)
    if not trouve:
        raise ValueError(f"délai non reconnu : {delai!r} (exemple attendu : « 30 jours »)")
    n, unite = int(trouve.group(1)), trouve.group(2)
    signe = -1 if re.search(r"\b(avant|before|prior)\b", texte) else 1

    if "ouvr" in unite or "business" in unite:  # lundi à vendredi, sans les jours fériés
        jour, restants = depart, n
        while restants:
            jour += timedelta(days=signe)
            if jour.weekday() < 5:
                restants -= 1
        return jour
    if unite.startswith(("jour", "day")):
        return depart + timedelta(days=signe * n)
    if unite.startswith(("semaine", "week")):
        return depart + timedelta(weeks=signe * n)
    if unite.startswith(("mois", "month")):
        return depart + relativedelta(months=signe * n)
    return depart + relativedelta(years=signe * n)


@tool
def calculer_echeance(date: str, delai: str) -> str:
    """Calcule une date limite à partir d'une date de départ et d'un délai.
    date : date de départ au format AAAA-MM-JJ (par exemple 2014-05-08).
    delai : par exemple « 30 jours », « 5 jours ouvrés », « 2 mois », « 1 an » ;
    ajouter « avant » pour remonter dans le temps (« 30 jours avant »)."""
    try:
        depart = lire_date(date)
        return f"{ajouter_delai(depart, delai).isoformat()} (= {depart.isoformat()} + {delai})"
    except (ValueError, OverflowError) as erreur:
        return f"Erreur : {erreur}"


# --- outils liés à un contrat ---------------------------------------------------------------------


def formater_passages(passages: list[dict]) -> str:
    return "\n\n".join(f"[page {p['page']}]\n{p['texte']}" for p in passages)


def extraire(fichier: str, sujet: str = "", k: int = 4, fournisseur: str | None = None) -> ListeObligations:
    """Obligations et droits trouvés dans les k passages les plus proches du sujet,
    validés par Pydantic. Les entrées qui citent une page absente des passages sont écartées."""
    requete = sujet or "obligations and rights of each party: shall, must, agrees to, may, is entitled to"
    passages = rechercher(requete, k=k, fichier=fichier)
    resultat = llm(fournisseur).with_structured_output(ListeObligations).invoke(
        [SystemMessage(CONSIGNES_EXTRACTION), HumanMessage(formater_passages(passages))]
    )
    pages, vues, gardees = {p["page"] for p in passages}, set(), []
    for o in resultat.obligations:
        cle = (o.partie, o.type, o.description)
        if o.page in pages and cle not in vues:  # page inventée ou doublon : on écarte
            vues.add(cle)
            gardees.append(o)
    resultat.obligations = gardees
    return resultat


def creer_outils(fichier: str, fournisseur: str | None = None) -> list[BaseTool]:
    @tool
    def rechercher_clause(requete: str) -> str:
        """Cherche dans le contrat les passages les plus pertinents pour la requête.
        Renvoie le texte de chaque passage avec sa source (fichier, page)."""
        passages = rechercher(requete, k=5, fichier=fichier)
        return f"Passages trouvés dans {fichier} :\n\n" + formater_passages(passages)

    @tool
    def extraire_obligations(sujet: str = "") -> str:
        """Liste les obligations et les droits de chaque partie, en JSON (partie, type, description,
        echeance, montant, page). sujet (facultatif) : thème à cibler, par exemple « payment »."""
        try:
            liste = extraire(fichier, sujet, fournisseur=fournisseur)
        except (ValidationError, OutputParserException) as erreur:
            return f"Erreur : la sortie du modèle n'est pas conforme au schéma Obligation ({erreur})"[:500]
        resultat = json.dumps([o.model_dump() for o in liste.obligations], ensure_ascii=False)
        incomplets = sum(o.echeance is None or o.montant is None for o in liste.obligations)
        if incomplets:
            resultat += (
                f"\nÀ vérifier : échéance ou montant absent pour {incomplets} élément(s). "
                "Cherche-les avec rechercher_clause avant de répondre."
            )
        return resultat

    return [rechercher_clause, extraire_obligations, calculer_echeance]
