"""LLM utilisé par le RAG et par l'agent, choisi par LLM_PROVIDER dans .env (ollama ou openai)."""

import os
import sys
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

load_dotenv()


@lru_cache
def llm() -> BaseChatModel:
    """LLM choisi par LLM_PROVIDER dans .env (ollama ou openai)."""
    fournisseur = os.getenv("LLM_PROVIDER", "ollama")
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

        modele = os.getenv("OPENAI_MODEL")
        if not modele:
            sys.exit("LLM_PROVIDER=openai : définis aussi OPENAI_MODEL dans .env")
        return ChatOpenAI(model=modele, temperature=0)
    sys.exit(f"LLM_PROVIDER inconnu : {fournisseur!r} (attendu : ollama ou openai)")
