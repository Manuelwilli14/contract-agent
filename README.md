# contract-agent

Agent d'analyse de contrats : il lit des contrats PDF, les indexe dans Qdrant
et répond aux questions à leur sujet via une interface Gradio.
Évalué sur le jeu de données CUAD.

## Installation

1. Installer les dépendances : `uv sync`
2. Installer [Ollama](https://ollama.com) puis les modèles :
   `ollama pull qwen2.5:3b` (LLM) et `ollama pull nomic-embed-text` (embeddings)
3. Créer un fichier `.env` à la racine :

   ```
   LLM_PROVIDER=ollama
   OLLAMA_MODEL=qwen2.5:3b
   OLLAMA_BASE_URL=http://localhost:11434
   ```

   Le fichier `.env` n'est jamais versionné.

4. Télécharger [CUAD v1](https://www.atticusprojectai.org/cuad) et le décompresser
   dans `data/cuad/` (on doit obtenir `data/cuad/CUAD_v1/master_clauses.csv`).

## Indexation et recherche

```
uv run python src/ingest.py                   # lit data/raw/**/*.pdf et (re)crée l'index qdrant_db/
uv run python src/retriever.py "termination"  # affiche les 5 passages les plus proches
uv run python src/retriever.py "termination" --fichier "NOM.pdf" -k 3
```

Pour poser une question au contrat (réponse en français, avec citations) :

```
uv run python src/rag.py "Which law governs this agreement?" --fichier "NOM.pdf"
uv run python src/rag.py --test   # questions de data/questions_test.json + vérifications
```

Pour interroger l'agent, qui choisit lui-même ses outils (`rechercher_clause`,
`extraire_obligations`, `calculer_echeance`) et affiche chaque appel :

```
uv run python src/agent.py --fichier "NOM.pdf"   # question du point de contrôle
uv run python src/agent.py "Quelle est la durée du contrat ?" --fichier "NOM.pdf"
```

Chaque passage (800 à 1 000 caractères, chevauchement de 150) garde le fichier,
la page et son numéro pour les citations. Sur processeur, l'indexation des
15 PDF prend environ 7 minutes.

## Structure

```
data/raw/develop/     3 contrats CUAD pour le développement
data/raw/evaluation/  10 contrats CUAD pour l'évaluation
data/raw/demo/        contrats publics en français pour la démo
data/cuad/            CUAD v1 (PDF, textes, master_clauses.csv), non versionné
qdrant_db/            index Qdrant local créé par ingest.py, non versionné
src/ingest.py      lecture des PDF, découpage, indexation
src/retriever.py   recherche dans Qdrant
src/llm.py         LLM choisi dans .env (Ollama ou OpenAI), partagé par le RAG et l'agent
src/rag.py         réponse avec citations [n] à partir des 5 passages les plus proches
data/questions_test.json  questions de test avec réponse et page attendues
src/tools.py       outils de l'agent
src/agent.py       construction de l'agent
src/app.py         interface Gradio
src/evaluate.py    évaluation sur CUAD
```
