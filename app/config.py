"""
config.py - every setting the app needs, in one place.

Settings come from environment variables (or a .env file), so the same code
can run on a laptop, in Docker or in the cloud without editing any code.
This is the "12-factor app" idea: keep config out of the code.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Read a .env file if one exists (it is ignored by git, so API keys stay private).
load_dotenv()

# The project root folder: the folder that contains "app/", "data/", "eval/".
ROOT = Path(__file__).resolve().parent.parent

# ---- Data locations ---------------------------------------------------------
RAW_DATA_FILE = ROOT / "data" / "raw" / "epl_2024-25.json"   # real match results
DOCS_DIR = ROOT / "data" / "docs"                             # hand-written text documents
DB_PATH = Path(os.getenv("DB_PATH", ROOT / "data" / "epl.db"))          # SQLite database
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT / "data" / "chroma"))    # vector store
LOG_DIR = Path(os.getenv("LOG_DIR", ROOT / "logs"))

SEASON = "2024/25"

# ---- LLM settings -----------------------------------------------------------
# Which LLM provider to use: "groq", "gemini" or "azure_openai".
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()

# Model names. Each one can be changed in .env without touching the code.
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")

# ---- Guardrail settings -----------------------------------------------------
MAX_QUESTION_CHARS = 500     # refuse very long inputs (cost + prompt-injection risk)
MAX_SQL_ROWS = 50            # never send more than 50 rows to the LLM
MAX_SQL_ATTEMPTS = 2         # if the generated SQL fails, let the LLM fix it once
RAG_TOP_K = 4                # how many documents to retrieve
RAG_MAX_DISTANCE = 0.65      # cosine distance: bigger = less similar. Above this = "no source"
