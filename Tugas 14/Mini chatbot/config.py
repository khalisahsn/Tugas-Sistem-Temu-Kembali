"""Konfigurasi terpusat untuk Nusa Akademika (asisten informasi akademik UNM).

Nilai dapat diubah lewat file .env (lihat .env.example) atau variabel
lingkungan. Semua path bersifat absolut agar aman dijalankan dari mana pun.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# ---------------------------------------------------------------------------
# Path
# ---------------------------------------------------------------------------
CSV = ROOT / "dataset_20_dokumen_resmi_UNM.csv"
DOCS = ROOT / "data" / "documents"
INDEX = ROOT / "indexes"
EVAL = ROOT / "evaluation"

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

TOP_RETRIEVE = int(os.getenv("TOP_RETRIEVE", "20"))
TOP_CANDIDATES = int(os.getenv("TOP_CANDIDATES", "20"))
TOP_CONTEXT = int(os.getenv("TOP_CONTEXT", "5"))
RRF_K = int(os.getenv("RRF_K", "60"))

# Batas teks konteks yang dikirim ke LLM (karakter) agar prompt tidak
# melebihi batas model dan tetap cepat.
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "9000"))
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))

# ---------------------------------------------------------------------------
# LLM (API kompatibel OpenAI)
# ---------------------------------------------------------------------------
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1600"))
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "90"))

# Endpoint OpenAI-compatible milik Google Gemini.
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

# ---------------------------------------------------------------------------
# Download / OCR
# ---------------------------------------------------------------------------
DOWNLOAD_TIMEOUT = int(os.getenv("DOWNLOAD_TIMEOUT", "90"))
OCR_ENABLED = os.getenv("OCR_ENABLED", "1").lower() not in {"0", "false", "no"}
OCR_LANG = os.getenv("OCR_LANG", "ind")

# Tesseract di Windows biasanya tidak masuk PATH otomatis. Tambahkan lokasi
# instalasi standar dan cari data bahasa Indonesia di beberapa lokasi umum.
TESSERACT_DIR = Path(os.getenv("TESSERACT_DIR", r"C:\Program Files\Tesseract-OCR"))
if (TESSERACT_DIR / "tesseract.exe").exists():
    os.environ["PATH"] = str(TESSERACT_DIR) + os.pathsep + os.environ.get("PATH", "")

if not os.getenv("TESSDATA_PREFIX"):
    _tessdata_candidates = [
        ROOT / "tessdata",
        Path(os.getenv("LOCALAPPDATA", "")) / "tessdata",
        TESSERACT_DIR / "tessdata",
    ]
    for _candidate in _tessdata_candidates:
        if (_candidate / f"{OCR_LANG}.traineddata").exists():
            os.environ["TESSDATA_PREFIX"] = str(_candidate)
            break

for _directory in (DOCS, INDEX, EVAL):
    _directory.mkdir(parents=True, exist_ok=True)
