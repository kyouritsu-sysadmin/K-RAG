import os
import logging
import logging.handlers
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware
from api.routes import base_router, chat_router

# Load environment before any top-level os.getenv calls
load_dotenv()

# ── Pipeline Logging Setup ──────────────────────────────────────────────────
_LOG_DIR = Path(__file__).parent / "logs"
_LOG_DIR.mkdir(exist_ok=True)

_log_fmt = logging.Formatter(
    "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
_file_handler = logging.handlers.RotatingFileHandler(
    _LOG_DIR / "pipeline_execution.log",
    maxBytes=10 * 1024 * 1024,  # 10 MB
    backupCount=5,
    encoding="utf-8",
)
_file_handler.setFormatter(_log_fmt)
_file_handler.setLevel(logging.DEBUG)

# Attach to the root logger so all modules write to this file
_root_logger = logging.getLogger()
_root_logger.setLevel(logging.DEBUG)
_root_logger.addHandler(_file_handler)

logger = logging.getLogger("main")
logger.info("Server starting — logs writing to %s", _LOG_DIR / "pipeline_execution.log")

# Clean up hosts and origins by stripping whitespace/quotes
_HOSTS = [h.strip().strip("'\"") for h in os.getenv("HOSTS", "127.0.0.1").split(',') if h.strip()]
_CORS_STR = os.getenv("CORS_ORIGINS", "").strip().strip("'\"")
_CORS_ORIGINS = [o.strip() for o in _CORS_STR.split(',') if o.strip()]

# Starlette's CORSMiddleware forbids allow_origins=["*"] when allow_credentials=True.
# If CORS_ORIGINS is empty or "*", we fallback to a safe default if credentials are required.
if not _CORS_ORIGINS or "*" in _CORS_ORIGINS:
    # In production, this should be specific. For dev/local, we use the values we set in .env
    _CORS_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]

app = FastAPI(
    title="K-RAG",
    description="Multi-Agentic RAG API for Kyoritsu",
    version="1.0.0"
)

app.add_middleware(ProxyHeadersMiddleware, trusted_hosts=_HOSTS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods for the API
    allow_headers=["*"],  # Allow all headers to prevent preflight failures
)

app.include_router(base_router)
app.include_router(chat_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, port = 8000)