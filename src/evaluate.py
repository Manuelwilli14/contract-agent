"""Évaluation : détection des clauses annotées par CUAD, et questions de test notées par un LLM juge.

Usage :
  uv run python src/evaluate.py cuad                  # 10 contrats d'évaluation × 5 catégories
  uv run python src/evaluate.py cuad --jeu develop    # 3 contrats de développement (réglages)
  uv run python src/evaluate.py cuad --agent --categories "Termination For Convenience"
                                                      # même question posée à l'agent complet (lent)
  uv run python src/evaluate.py questions             # questions de test : temps, citations, note du juge
  ajouter --fournisseur openai pour utiliser l'API (clé dans .env)

Les résultats sont écrits dans resultats/.
"""

import argparse
import ast
import json
import re
import sys
import time

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agent import creer_agent, interroger
from ingest import COLLECTION, DOSSIER_PDF, RACINE, client_qdrant, filtre_fichier
from llm import fournisseur_par_defaut, llm
from rag import FICHIER_QUESTIONS, repondre
from retriever import rechercher

FICHIER_CUAD = RACINE / "data" / "cuad" / "CUAD_v1" / "master_clauses.csv"
DOSSIER_RESULTATS = RACINE / "resultats"

# Pour chaque catégorie : la requête de recherche (en anglais, comme les contrats), une description
# en français et la définition officielle de CUAD (CUAD_v1_README.txt). Les requêtes ont été
# choisies en comparant plusieurs formulations sur les 3 contrats de développement uniquement.
CATEGORIES = {
    "Governing Law": {
        "requete": "governed by the laws of the State of",
        "description": "la loi (d'un État ou d'un pays) qui régit le contrat",
        "definition": "Which state/country's law governs the interpretation of the contract?",
    },
    "Renewal Term": {
        "requete": "term of the agreement and automatic renewal",
        "description": "le renouvellement du contrat à la fin de sa durée initiale (reconduction "
                       "automatique ou prolongation sur demande d'une partie)",
        "definition": "What is the renewal term after the initial term expires? This includes automatic "
                      "extensions and unilateral extensions with prior notice.",
    },
    "Termination For Convenience": {
        "requete": "may terminate this agreement at any time",
        "description": "le droit pour une partie de résilier le contrat sans motif, par un simple préavis "
                       "(par exemple « may terminate this Agreement at any time, with or without cause »)",
        "definition": "Can a party terminate this contract without cause (solely by giving a notice and "
                      "allowing a waiting period to expire)?",
    },
    "Cap On Liability": {
        "requete": "limitation of liability",
        "description": "une clause qui limite la responsabilité d'une partie : plafond de montant, exclusion "
                       "des dommages indirects ou délai maximal pour agir (par exemple « liability shall not "
                       "exceed » ou « in no event shall be liable for indirect or consequential damages »)",
        "definition": "Does the contract include a cap on liability upon the breach of a party's "
                      "obligation? This includes time limitation for the counterparty to bring claims or "
                      "maximum amount for recovery.",
    },
    "Exclusivity": {
        "requete": "exclusivity",
        "description": "un engagement d'exclusivité : ne pas travailler avec d'autres partenaires, "
                       "représentant ou fournisseur exclusif, interdiction de vendre à des tiers",
        "definition": "Is there an exclusive dealing commitment with the counterparty? This includes a "
                      "commitment to procure all requirements from one party of certain technology, goods, "
                      "or services or a prohibition on licensing or selling technology, goods or services "
                      "to third parties, or a prohibition on collaborating or working with other parties.",
    },
}

CONSIGNES_DETECTION = """Tu cherches dans un contrat une clause d'un type précis.
Tu reçois la description de ce type de clause et des passages numérotés du contrat.
Si un des passages contient une clause de ce type : copie la phrase dans citation, donne le numéro
du passage dans passage et réponds presente = true.
Sinon : citation = null, passage = null et presente = false."""


# La citation vient en premier : le petit modèle décide mieux après avoir recopié la preuve
# (essai sur les contrats de développement).
class Detection(BaseModel):
    citation: str | None = Field(description="la phrase du passage qui contient la clause, copiée mot pour mot, ou null")
    passage: int | None = Field(description="numéro de ce passage, null si aucun")
    presente: bool


CONSIGNES_JUGE = """Tu es un correcteur. Tu compares la réponse d'un assistant à la réponse attendue.
exacte = true si la réponse de l'assistant donne l'information attendue (même formulée autrement ou
dans une autre langue) et ne la contredit pas. exacte = false si l'information manque ou est fausse.
Si la réponse attendue est « aucune » (question hors sujet), exacte = true seulement si l'assistant
dit ne pas trouver l'information."""


class Note(BaseModel):
    justification: str = Field(description="une phrase")
    exacte: bool


# --- comparaison avec les annotations ------------------------------------------------------------


def mots(texte: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", texte.lower())


def contient(texte: str, extraits: list[str], n: int = 6) -> bool:
    """Vrai si le texte reprend au moins n mots consécutifs d'un des extraits annotés par CUAD."""
    texte = f" {' '.join(mots(texte))} "
    for extrait in extraits:
        m = mots(extrait)
        for i in range(max(1, len(m) - n + 1)):
            if f" {' '.join(m[i:i + n])} " in texte:
                return True
    return False


def passages_du_contrat(fichier: str) -> list[dict]:
    points, _ = client_qdrant().scroll(
        COLLECTION, scroll_filter=filtre_fichier(fichier), limit=10_000, with_payload=["page", "texte"]
    )
    return [p.payload for p in points]


def annotations() -> pd.DataFrame:
    return pd.read_csv(FICHIER_CUAD).set_index("Filename")


# --- détection d'une clause ----------------------------------------------------------------------


def detecter(fichier: str, categorie: str, fournisseur: str | None = None) -> tuple[bool, list[dict], int | None]:
    """Cherche les 5 passages les plus proches de la catégorie (comme l'outil rechercher_clause),
    puis demande au LLM si l'un d'eux contient la clause. Renvoie (présente, passages, n° cité)."""
    c = CATEGORIES[categorie]
    passages = rechercher(c["requete"], k=5, fichier=fichier)
    blocs = "\n\n".join(f"[{n}] (page {p['page']})\n{p['texte']}" for n, p in enumerate(passages, start=1))
    question = f"Un de ces passages contient-il une clause « {categorie} », c'est-à-dire {c['description']} ?"
    message = (
        f"{question}\nDéfinition de CUAD : {c['definition']}\n\nPassages du contrat :\n\n{blocs}\n\n{question}"
    )
    resultat = llm(fournisseur).with_structured_output(Detection).invoke(
        [SystemMessage(CONSIGNES_DETECTION), HumanMessage(message)]
    )
    cite = resultat.passage if resultat.passage and 1 <= resultat.passage <= len(passages) else None
    return resultat.presente, passages, cite


def demander_a_l_agent(fichier: str, categorie: str, fournisseur: str | None = None) -> tuple[bool, list[int], str]:
    """Pose la question à l'agent complet. Renvoie (présente, pages citées, réponse)."""
    c = CATEGORIES[categorie]
    question = (
        f"Le contrat contient-il une clause « {categorie} », c'est-à-dire {c['description']} ?\n"
        "Commence ta réponse par OUI ou NON, puis cite la page."
    )
    reponse, _ = interroger(creer_agent(fichier, fournisseur), question)
    presente = bool(re.match(r"\W*oui\b", reponse, re.IGNORECASE))
    pages = sorted({int(n) for n in re.findall(r"\bpages?\s*(\d+)", reponse, re.IGNORECASE)})
    return presente, pages, reponse


def nom_resultat(jeu: str, avec_agent: bool, fournisseur: str) -> str:
    return f"cuad_{jeu}_{'agent' if avec_agent else 'detection'}_{fournisseur}"


def evaluer_cuad(jeu: str, categories: list[str], fournisseur: str, avec_agent: bool) -> pd.DataFrame:
    cuad = annotations()
    fichiers = sorted(p.name for p in (DOSSIER_PDF / jeu).glob("*.pdf"))
    sortie = DOSSIER_RESULTATS / f"{nom_resultat(jeu, avec_agent, fournisseur)}.csv"
    lignes, total = [], len(fichiers) * len(categories)
    for fichier in fichiers:
        tous = passages_du_contrat(fichier)
        for categorie in categories:
            extraits = ast.literal_eval(cuad.loc[fichier, categorie])
            pages_clause = sorted({p["page"] for p in tous if contient(p["texte"], extraits)})
            debut = time.perf_counter()
            if avec_agent:
                presente, pages_citees, reponse = demander_a_l_agent(fichier, categorie, fournisseur)
                dans_recherche = None
                citation_ok = bool(set(pages_citees) & set(pages_clause))
            else:
                presente, passages, cite = detecter(fichier, categorie, fournisseur)
                dans_recherche = any(contient(p["texte"], extraits) for p in passages)
                pages_citees = [passages[cite - 1]["page"]] if cite else []
                citation_ok = bool(cite) and contient(passages[cite - 1]["texte"], extraits)
                reponse = ""
            secondes = time.perf_counter() - debut
            lignes.append({
                "fichier": fichier, "categorie": categorie, "attendu": bool(extraits), "predit": presente,
                "pages_clause": pages_clause, "pages_citees": pages_citees, "citation_correcte": citation_ok,
                "clause_dans_les_5_passages": dans_recherche, "secondes": round(secondes, 1),
                "reponse": " ".join(reponse.split())[:500],
            })
            verdict = "OK" if presente == bool(extraits) else "ERREUR"
            print(f"[{len(lignes):2}/{total}] {verdict:6} {categorie:<28} attendu={bool(extraits)!s:5} "
                  f"prédit={presente!s:5} citée={pages_citees} clause={pages_clause} "
                  f"({secondes:.0f} s) {fichier[:30]}", flush=True)
            pd.DataFrame(lignes).to_csv(sortie, index=False)  # sauvegarde au fil de l'eau
    return pd.DataFrame(lignes)


def metriques(details: pd.DataFrame) -> pd.DataFrame:
    """Précision, rappel et F1 par catégorie (la classe positive est « clause présente »)."""
    lignes = []
    groupes = [(c, g) for c, g in details.groupby("categorie", sort=False)] + [("Total", details)]
    for categorie, g in groupes:
        vp = int((g.attendu & g.predit).sum())
        fp = int((~g.attendu & g.predit).sum())
        fn = int((g.attendu & ~g.predit).sum())
        vn = int((~g.attendu & ~g.predit).sum())
        precision = vp / (vp + fp) if vp + fp else float("nan")
        rappel = vp / (vp + fn) if vp + fn else float("nan")
        f1 = 2 * vp / (2 * vp + fp + fn) if vp + fp + fn else float("nan")
        trouves = g[g.attendu & g.predit]
        recherche = g[g.attendu].clause_dans_les_5_passages.dropna()
        lignes.append({
            "Catégorie": categorie, "Clauses présentes": f"{vp + fn}/{len(g)}",
            "VP": vp, "FP": fp, "FN": fn, "VN": vn,
            "Précision": precision, "Rappel": rappel, "F1": f1,
            "Exactitude": (vp + vn) / len(g),
            "Bonne citation": trouves.citation_correcte.mean() if len(trouves) else float("nan"),
            "Clause dans les 5 passages": recherche.astype(float).mean() if len(recherche) else float("nan"),
            "Temps moyen (s)": g.secondes.mean(),
        })
    return pd.DataFrame(lignes)


def en_markdown(tableau: pd.DataFrame) -> str:
    def cellule(v):
        if isinstance(v, float):
            return "–" if pd.isna(v) else (f"{v:.0f}" if abs(v) >= 2 else f"{v:.2f}")
        return str(v)

    entete = "| " + " | ".join(tableau.columns) + " |\n|" + "---|" * len(tableau.columns) + "\n"
    return entete + "\n".join("| " + " | ".join(cellule(v) for v in ligne) + " |" for ligne in tableau.values)


# --- questions de test, notées par un LLM juge -----------------------------------------------------


def evaluer_questions(fournisseur: str) -> pd.DataFrame:
    juge = llm(fournisseur).with_structured_output(Note)
    lignes = []
    for i, q in enumerate(json.loads(FICHIER_QUESTIONS.read_text(encoding="utf-8")), start=1):
        debut = time.perf_counter()
        r = repondre(q["question"], fichier=q["fichier"], fournisseur=fournisseur)
        secondes = time.perf_counter() - debut
        # Un refus (« je ne trouve pas… [2] ») ne compte pas comme une citation.
        pages = sorted({r["passages"][n - 1]["page"] for n in r["citations"]}) if r["trouve"] else []
        note = juge.invoke([SystemMessage(CONSIGNES_JUGE), HumanMessage(
            f"Question : {q['question']}\nRéponse attendue : {q['attendu'] or 'aucune (question hors sujet)'}\n"
            f"Réponse de l'assistant : {r['reponse']}"
        )])
        lignes.append({
            "question": q["question"], "attendu": q["attendu"], "reponse": r["reponse"],
            "secondes": round(secondes, 1), "pages_citees": pages, "pages_attendues": q["pages"],
            "cite_une_page": bool(pages), "bonne_page": bool(set(pages) & set(q["pages"])),
            "exacte_selon_le_juge": note.exacte, "justification_du_juge": note.justification,
        })
        print(f"[{i}] ({secondes:.0f} s) juge : {'exacte' if note.exacte else 'inexacte'} | pages {pages} | "
              f"{' '.join(r['reponse'].split())[:150]}", flush=True)
    resultat = pd.DataFrame(lignes)
    resultat.to_csv(DOSSIER_RESULTATS / f"questions_{fournisseur}.csv", index=False)
    return resultat


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("quoi", choices=["cuad", "questions"])
    parser.add_argument("--fournisseur", default=fournisseur_par_defaut(), help="ollama ou openai")
    parser.add_argument("--agent", action="store_true", help="poser la question à l'agent complet")
    parser.add_argument("--jeu", default="evaluation", choices=["evaluation", "develop"])
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES), choices=list(CATEGORIES))
    args = parser.parse_args()
    DOSSIER_RESULTATS.mkdir(exist_ok=True)

    try:
        if args.quoi == "cuad":
            details = evaluer_cuad(args.jeu, args.categories, args.fournisseur, args.agent)
            tableau = en_markdown(metriques(details))
            nom = nom_resultat(args.jeu, args.agent, args.fournisseur)
            (DOSSIER_RESULTATS / f"{nom}.md").write_text(tableau + "\n", encoding="utf-8")
            print("\n" + tableau)
        else:
            resultat = evaluer_questions(args.fournisseur)
            print(f"\nExactes selon le juge : {resultat.exacte_selon_le_juge.sum()}/{len(resultat)}"
                  f" | citent une page : {resultat.cite_une_page.sum()}/{len(resultat)}"
                  f" | temps moyen : {resultat.secondes.mean():.0f} s")
    except ValueError as erreur:  # LLM mal configuré dans .env
        sys.exit(str(erreur))
    finally:
        client_qdrant().close()


if __name__ == "__main__":
    main()
