# contract-agent : agent IA d'analyse de contrats

Lire un contrat pour retrouver une clause de résiliation, une échéance de paiement ou la loi
applicable prend du temps. Cet agent lit un contrat PDF et :

- **répond aux questions en citant les pages** du contrat ;
- **extrait les obligations, les droits et les échéances** dans un tableau exportable en CSV ;
- **calcule les dates limites** en Python (le LLM ne fait jamais les calculs de dates).

Il tourne **entièrement en local** (Ollama, Qdrant) sur un PC portable sans carte graphique :
les données du contrat ne quittent pas la machine. Une API (OpenAI) peut être choisie en option.
Sa qualité est **mesurée** sur le jeu de données CUAD, annoté par des juristes.

![Démonstration](docs/demo.gif)

## Architecture

```mermaid
flowchart LR
    PDF[Contrat PDF] --> Lecture[PyMuPDF<br/>texte page par page]
    Lecture --> Decoupage[Passages de 800 à 1 000 caractères<br/>chevauchement de 150]
    Decoupage --> Embeddings[Embeddings<br/>nomic-embed-text]
    Embeddings --> Qdrant[(Qdrant<br/>mode local)]
    Interface[Interface Gradio] --> Agent[Agent LangChain / LangGraph<br/>qwen2.5:3b local ou API]
    Agent --> R[rechercher_clause]
    Agent --> E[extraire_obligations<br/>JSON validé par Pydantic]
    Agent --> C[calculer_echeance<br/>Python pur]
    R --> Qdrant
    E --> Qdrant
    MCP[Serveur MCP] --> R & E & C
```

1. **Indexation** (`src/ingest.py`) : chaque page est lue avec PyMuPDF, découpée en passages qui
   gardent le fichier, la page et leur numéro, puis transformée en vecteurs et rangée dans Qdrant.
2. **Recherche** (`src/retriever.py`) : les 5 passages les plus proches de la question, dans le
   contrat choisi.
3. **Agent** (`src/agent.py`, `src/tools.py`) : le LLM choisit lui-même ses outils. Chaque appel
   d'outil est affiché (console et interface).
4. **Interface** (`src/app.py`) : envoi d'un PDF, discussion, onglet Obligations avec export CSV,
   choix du modèle (local ou API).
5. **Évaluation** (`src/evaluate.py`) : comparaison avec les annotations de CUAD.
6. **Serveur MCP** (`src/mcp_server.py`) : les outils sont utilisables depuis un assistant compatible MCP.

## Installation

1. Installer les dépendances : `uv sync`
2. Installer [Ollama](https://ollama.com) puis les modèles :
   `ollama pull qwen2.5:3b` (LLM) et `ollama pull nomic-embed-text` (embeddings)
3. Créer un fichier `.env` à la racine :

   ```
   LLM_PROVIDER=ollama
   OLLAMA_MODEL=qwen2.5:3b
   OLLAMA_BASE_URL=http://localhost:11434

   # Facultatif : pour choisir « API (OpenAI) » dans l'interface
   # OPENAI_API_KEY=...
   # OPENAI_MODEL=...
   ```

   Le fichier `.env` n'est jamais versionné.

4. Télécharger [CUAD v1](https://www.atticusprojectai.org/cuad) et le décompresser
   dans `data/cuad/` (on doit obtenir `data/cuad/CUAD_v1/master_clauses.csv`).
   Utile seulement pour l'évaluation.
5. Construire l'index : `uv run python src/ingest.py` (environ 7 minutes sur processeur).

## Utilisation

### Interface web

```
uv run python src/app.py   # puis ouvrir http://127.0.0.1:7860
```

- **Ajouter un contrat** : le PDF envoyé est copié dans `data/raw/uploads/` et indexé
  aussitôt, sans reconstruire tout l'index.
- **Discussion** : questions à l'agent sur le contrat choisi ; chaque appel d'outil
  s'affiche dans une bulle repliable.
- **Obligations** : tableau des obligations et des droits, exportable en CSV
  (séparateur `;`, s'ouvre directement dans Excel).
- **Modèle** : local (Ollama) ou API (OpenAI, voir `.env`).

L'interface garde l'index ouvert : l'arrêter avant de lancer `ingest.py`, `evaluate.py`
ou le serveur MCP.

### En ligne de commande

```
uv run python src/retriever.py "termination" --fichier "NOM.pdf" -k 3   # passages les plus proches
uv run python src/rag.py "Which law governs this agreement?" --fichier "NOM.pdf"
uv run python src/rag.py --test                                         # questions de test
uv run python src/agent.py "Quelle est la durée du contrat ?" --fichier "NOM.pdf"
```

### Serveur MCP

```
uv run python src/mcp_server.py   # transport stdio
```

Il expose `contrats_indexes`, `rechercher_clause`, `extraire_obligations` et `calculer_echeance`.
Exemple de configuration d'un client MCP :

```json
"contract-agent": {
  "command": "uv",
  "args": ["run", "--directory", "CHEMIN/VERS/contract-agent", "python", "src/mcp_server.py"]
}
```

### Évaluation

```
uv run python src/evaluate.py cuad          # 10 contrats d'évaluation × 5 catégories de clauses
uv run python src/evaluate.py questions     # questions de test : temps, pages citées, LLM juge
uv run python src/evaluate.py cuad --agent --categories "Termination For Convenience"
```

Ajouter `--fournisseur openai` pour mesurer l'API. Les résultats sont écrits dans `resultats/`.

## Résultats

Tous les chiffres ci-dessous ont été mesurés avec le modèle local `qwen2.5:3b` sur un PC portable
(i5 de 11e génération, 8 Go de RAM, sans carte graphique).

### Détection de clauses sur CUAD (étape 6)

10 contrats CUAD réservés à l'évaluation, jamais utilisés pendant les réglages, × 5 catégories de
clauses = 50 cas. Pour chaque cas, le programme cherche les 5 passages les plus proches (comme l'outil
`rechercher_clause`), puis le modèle dit si l'un d'eux contient la clause et lequel. La réponse est
comparée aux annotations des juristes de CUAD.

| Catégorie | Clause présente | Précision | Rappel | F1 | Bonne citation | Clause dans les 5 passages |
|---|---|---|---|---|---|---|
| Governing Law | 10/10 | 1,00 | 0,90 | 0,95 | 0,67 | 1,00 |
| Renewal Term | 6/10 | 1,00 | 0,50 | 0,67 | 1,00 | 1,00 |
| Termination For Convenience | 4/10 | 0,40 | 0,50 | 0,44 | 0,50 | 0,75 |
| Cap On Liability | 9/10 | 1,00 | 0,78 | 0,88 | 0,86 | 1,00 |
| Exclusivity | 5/10 | 0,60 | 0,60 | 0,60 | 0,67 | 0,80 |
| **Total (50 cas)** | 34/50 | **0,83** | **0,71** | **0,76** | 0,75 | 0,94 |

- **Bonne citation** : parmi les clauses trouvées, part des cas où le passage cité contient bien le
  texte annoté par les juristes.
- **Clause dans les 5 passages** : part des clauses présentes que la recherche a fait remonter.
  La recherche n'est pas le point faible (94 %) : sur 15 erreurs, 5 sont des fausses alertes et
  9 des oublis alors que le bon passage était sous les yeux du modèle ; 1 seul oubli vient de la recherche.
- Le modèle voit trop facilement une résiliation sans motif (3 fausses alertes sur 6 contrats
  qui n'en ont pas). Pour le renouvellement, il a deux fois cité le bon passage avant de répondre « absente ».
- *Expiration Date*, proposée par le plan, a été remplacée par *Exclusivity* : elle est présente
  dans les 10 contrats et ne permettait donc pas de mesurer les fausses alertes.
- Requêtes et consignes réglées sur les 3 contrats de développement uniquement : par exemple,
  *Cap On Liability* y passait de 0/3 à 3/3 en demandant au modèle de recopier la phrase qui
  prouve la clause avant de répondre.
- Avec 10 contrats, un cas de plus ou de moins change un score de 10 points : ce sont des ordres
  de grandeur. Détail de chaque cas : [`resultats/cuad_evaluation_detection_ollama.csv`](resultats/cuad_evaluation_detection_ollama.csv).

### Questions de test et LLM juge (étapes 2 et 5)

Les 6 questions de [`data/questions_test.json`](data/questions_test.json), posées au RAG avec
citations, puis notées par un « LLM juge » (le même modèle local) et relues à la main.

| Question | Temps | Page citée | Juge | Relecture |
|---|---|---|---|---|
| Can either party terminate this agreement at any time, and how? | 204 s | bonne | inexacte | en partie juste : oublie que l'Affiliate peut aussi résilier |
| Which law governs this agreement? | 94 s | aucune | inexacte | fausse : « je ne trouve pas », alors que la loi du Nevada est p. 13 |
| Is the Company's liability capped, and up to what amount? | 92 s | aucune | inexacte | fausse : « je ne trouve pas », alors que le plafond est p. 7 |
| How is the advertising revenue shared between the parties? | 232 s | bonne | exacte | juste |
| Dans quels cas la DINUM peut-elle suspendre ou résilier le Service ? | 98 s | bonne | inexacte | en partie juste : le 2e cas mélange deux phrases de la p. 11 |
| Quelle est la capitale de l'Australie ? (hors sujet) | 42 s | – | inexacte | juste : le refus est la bonne réponse |

Bilan : 2 réponses justes, 2 en partie justes, 2 fausses. Le juge local se trompe sur la question
hors sujet et certaines de ses explications sont fausses : un modèle de cette taille ne suffit pas
pour juger. Les réponses varient aussi d'une exécution à l'autre (à l'étape 2, la question sur la
loi applicable avait obtenu « Nevada, page 13 »).

### Local ou API (étape 5)

| Modèle | Temps moyen | Qualité |
|---|---|---|
| Local : `qwen2.5:3b` (Ollama) | 127 s par réponse RAG ; 3 à 6 min pour l'agent | voir ci-dessus |
| API : OpenAI | non mesuré (pas de clé d'API) | non mesuré |

Avec une clé dans `.env`, `uv run python src/evaluate.py questions --fournisseur openai` et
`uv run python src/evaluate.py cuad --fournisseur openai` remplissent la ligne manquante.

## Limites

- **Petit modèle local (3 milliards de paramètres).** Il se trompe sur des formulations
  juridiques (par exemple, il lit « with or without cause » comme une résiliation *pour faute*),
  et de petites variations de consigne changent ses réponses.
- **Lenteur sur processeur.** Environ 1 minute par réponse simple et 3 à 6 minutes pour l'agent
  sur un i5 de 11e génération avec 8 Go de RAM ; bien plus si la mémoire est saturée par
  d'autres applications.
- **Extraction non exhaustive.** L'onglet Obligations lit les 4 passages les plus proches du sujet,
  pas tout le contrat. Les échéances et les montants sont souvent laissés vides.
- **Embeddings anglais.** `nomic-embed-text` compare mal une question en français à un contrat en
  anglais : il faut poser la question dans la langue du contrat.
- **Évaluation sur 10 contrats.** Un cas de plus ou de moins change un score de 10 points :
  les chiffres donnent un ordre de grandeur, pas une mesure précise. L'évaluation porte sur la
  chaîne recherche + LLM utilisée par l'outil `rechercher_clause`, pas sur l'agent complet, trop
  lent sur ce PC (50 questions × 3 à 6 minutes). La commande est prête : `evaluate.py cuad --agent`.
- **Mode API non mesuré** faute de clé d'API (le code est prêt : `--fournisseur openai`).
- **LLM juge peu fiable** : c'est le même petit modèle qui note ses propres réponses ; ses notes
  ont été relues à la main.
- **PDF scannés non pris en charge** (pas d'OCR). Qdrant en mode local n'accepte qu'un
  programme à la fois.

## Pistes d'amélioration

- Un modèle plus grand : `qwen2.5:7b` avec plus de RAM, ou une API, puis relancer
  `evaluate.py --fournisseur openai` pour comparer.
- Des embeddings multilingues (`bge-m3`, `embeddinggemma`) pour poser les questions en français.
- Une recherche hybride (mots-clés + vecteurs) et un modèle de reclassement des passages.
- L'extraction des obligations sur tout le contrat, par lots de passages.
- Une évaluation plus large : plus de contrats CUAD (il y en a 510) et plus de catégories.
- De l'OCR pour les PDF scannés, et Qdrant en mode serveur pour plusieurs utilisateurs.

## Données et licence

- **CUAD v1** (Contract Understanding Atticus Dataset), The Atticus Project, licence
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). 13 contrats en sont repris dans
  `data/raw/develop/` et `data/raw/evaluation/` ; les annotations servent de référence pour l'évaluation.
- **Contrats de démonstration en français** : conditions générales d'utilisation publiques de
  FranceConnect et de HubEE (DINUM). Sources détaillées dans `data/raw/README.md`.

## Structure

```
data/raw/develop/     3 contrats CUAD pour le développement
data/raw/evaluation/  10 contrats CUAD réservés à l'évaluation
data/raw/demo/        contrats publics en français pour la démo
data/raw/uploads/     PDF envoyés depuis l'interface, non versionné
data/cuad/            CUAD v1 (PDF, textes, master_clauses.csv), non versionné
data/questions_test.json  questions de test avec réponse et page attendues
qdrant_db/            index Qdrant local créé par ingest.py, non versionné
resultats/            résultats de l'évaluation (CSV détaillés et tableaux)
docs/                 GIF de démonstration de l'interface
src/ingest.py         lecture des PDF, découpage, indexation
src/retriever.py      recherche dans Qdrant
src/llm.py            choix du LLM (Ollama ou OpenAI)
src/rag.py            réponse avec citations [n] à partir des 5 passages les plus proches
src/tools.py          outils de l'agent
src/agent.py          construction de l'agent
src/app.py            interface Gradio
src/evaluate.py       évaluation sur CUAD et LLM juge
src/mcp_server.py     serveur MCP
```
