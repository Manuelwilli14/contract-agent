"""LLM utilisé par le RAG et par l'agent : local (Ollama) ou API (OpenAI)."""

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

load_dotenv()

FOURNISSEURS = {"ollama": "Local (Ollama)", "openai": "API (OpenAI)"}


def fournisseur_par_defaut() -> str:
    return os.getenv("LLM_PROVIDER", "ollama")


@lru_cache
def llm(fournisseur: str | None = None) -> BaseChatModel:
    """LLM du fournisseur demandé, ou de LLM_PROVIDER dans .env.
    Lève ValueError si la configuration est incomplète."""
    fournisseur = fournisseur or fournisseur_par_defaut()
    if fournisseur == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0,
            # Par défaut Ollama coupe à 2 048 tokens en tronquant le début du message (les consignes).
            num_ctx=8192,
        )
    if fournisseur == "openai":
        from langchain_openai import ChatOpenAI

        manquantes = [v for v in ("OPENAI_API_KEY", "OPENAI_MODEL") if not os.getenv(v)]
        if manquantes:
            raise ValueError(f"Pour utiliser l'API OpenAI, définis {' et '.join(manquantes)} dans .env")
        return ChatOpenAI(model=os.environ["OPENAI_MODEL"], temperature=0)
    raise ValueError(f"LLM_PROVIDER inconnu : {fournisseur!r} (attendu : {', '.join(FOURNISSEURS)})")
