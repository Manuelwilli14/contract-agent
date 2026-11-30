# contract-agent

Agent d'analyse de contrats : il lit des contrats PDF, les indexe dans Qdrant
et répond aux questions à leur sujet via une interface Gradio.
Évalué sur le jeu de données CUAD.

## Installation

1. Installer les dépendances : `uv sync`
2. Installer [Ollama](https://ollama.com) puis le modèle : `ollama pull qwen2.5:3b`
3. Créer un fichier `.env` à la racine :

   ```
   LLM_PROVIDER=ollama
   OLLAMA_MODEL=qwen2.5:3b
   OLLAMA_BASE_URL=http://localhost:11434
   ```

   Le fichier `.env` n'est jamais versionné.

4. Télécharger [CUAD v1](https://www.atticusprojectai.org/cuad) et le décompresser
   dans `data/cuad/` (on doit obtenir `data/cuad/CUAD_v1/master_clauses.csv`).

## Structure

```
data/raw/develop/     3 contrats CUAD pour le développement
data/raw/evaluation/  10 contrats CUAD pour l'évaluation
data/raw/demo/        contrats publics en français pour la démo
data/cuad/            CUAD v1 (PDF, textes, master_clauses.csv), non versionné
src/ingest.py      lecture des PDF, découpage, indexation
src/retriever.py   recherche dans Qdrant
src/tools.py       outils de l'agent
src/agent.py       construction de l'agent
src/app.py         interface Gradio
src/evaluate.py    évaluation sur CUAD
```
