"""
Main FastAPI Application — the entry point for the AI API.

Sets up the app with CORS, lifespan management (startup/shutdown),
error handlers, and mounts the chat and RAG routers. This is the file
you point uvicorn at: `uvicorn main:app --reload --port 8000`

JS analogy: This is your Express app.js / server.js file — where you
configure middleware, mount routers, and start listening.
"""

import os                                                  # environment variables
import sys                                                 # stdout for logging
import logging                                             # structured logging
from contextlib import asynccontextmanager                 # for lifespan management
from typing import AsyncGenerator                          # type hint for lifespan

from fastapi import FastAPI, Request                       # the web framework and request object
from fastapi.middleware.cors import CORSMiddleware         # CORS middleware
from fastapi.responses import JSONResponse                 # custom JSON error responses
from dotenv import load_dotenv                             # load .env file
from openai import RateLimitError, APIConnectionError, APITimeoutError  # OpenAI error types

from routers import chat, rag                              # our API routers
from services.llm_service import LLMService                # LLM abstraction layer
from services.rag_service import RAGService                # RAG service

load_dotenv()                                              # load environment variables from .env

# --- Logging Setup ---

def setup_logging() -> logging.Logger:                     # configure application logging
    """Configure structured logging for the entire application."""
    log_level = os.getenv("LOG_LEVEL", "info").upper()     # read level from env, default info
    logger = logging.getLogger("ai_api")                   # root logger for the app
    logger.setLevel(getattr(logging, log_level, logging.INFO))  # set the level

    if not logger.handlers:                                # avoid duplicate handlers on reload
        handler = logging.StreamHandler(sys.stdout)        # log to stdout (Docker captures this)
        formatter = logging.Formatter(                     # structured format with timestamp
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


logger = setup_logging()                                   # initialize logging immediately

# --- Service Instances (initialized in lifespan) ---

llm_service: LLMService | None = None                      # global LLM service instance
rag_service: RAGService | None = None                      # global RAG service instance


# --- Lifespan Management ---

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:  # startup and shutdown logic
    """
    Manage application lifecycle: initialize services on startup, clean up on shutdown.

    This is FastAPI's replacement for @app.on_event("startup") / @app.on_event("shutdown").
    Like Express's app.listen() callback but with cleanup support.
    """
    global llm_service, rag_service                        # modify the global instances

    # --- Startup ---
    logger.info("Starting AI API...")

    openai_key = os.getenv("OPENAI_API_KEY")               # read API keys from environment
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")         # optional

    if not openai_key:                                     # fail fast if no API key
        logger.error("OPENAI_API_KEY not set — cannot start")
        raise RuntimeError("OPENAI_API_KEY environment variable is required")

    llm_service = LLMService(                              # initialize the LLM service
        openai_api_key=openai_key,
        anthropic_api_key=anthropic_key,
        default_model=os.getenv("DEFAULT_MODEL", "gpt-4o-mini"),
        default_temperature=float(os.getenv("DEFAULT_TEMPERATURE", "0.7")),
    )

    chroma_host = os.getenv("CHROMA_HOST")                 # None means use local in-memory
    chroma_port = int(os.getenv("CHROMA_PORT", "8001"))

    rag_service = RAGService(                              # initialize the RAG service
        llm_service=llm_service,
        collection_name=os.getenv("CHROMA_COLLECTION", "documents"),
        chroma_host=chroma_host,
        chroma_port=chroma_port,
    )

    # wire up dependency overrides so routers get the real service instances
    app.dependency_overrides[chat.get_llm_service] = lambda: llm_service
    app.dependency_overrides[rag.get_rag_service] = lambda: rag_service

    logger.info("AI API started successfully")
    logger.info(f"  LLM: {llm_service.default_model}")
    logger.info(f"  ChromaDB: {'remote' if chroma_host else 'local (in-memory)'}")

    yield                                                  # app is running — handle requests

    # --- Shutdown ---
    logger.info("Shutting down AI API...")
    if llm_service:                                        # log final usage stats
        summary = llm_service.usage.get_summary()
        logger.info(f"Session usage: {summary}")
    logger.info("AI API shut down cleanly")


# --- App Creation ---

app = FastAPI(                                             # create the FastAPI application
    title="AI Chat & RAG API",                             # shows in the auto-generated docs
    description=(                                          # API description for docs
        "Production AI API with chat, streaming, structured output, "
        "and RAG (Retrieval-Augmented Generation) endpoints. "
        "Built with FastAPI as the capstone project for the "
        "AI Engineering Course for JavaScript Developers."
    ),
    version="1.0.0",                                       # API version
    lifespan=lifespan,                                     # attach the lifespan manager
)


# --- CORS Middleware ---

cors_origins = os.getenv(                                  # read allowed origins from env
    "CORS_ORIGINS",
    "http://localhost:3000,http://localhost:5173,http://localhost:8000",  # sensible defaults
).split(",")

app.add_middleware(                                         # add CORS middleware (like cors npm package)
    CORSMiddleware,
    allow_origins=cors_origins,                            # which frontend domains can call the API
    allow_credentials=True,                                # allow cookies
    allow_methods=["*"],                                   # allow all HTTP methods
    allow_headers=["*"],                                   # allow all headers
)


# --- Error Handlers ---

@app.exception_handler(RateLimitError)                     # OpenAI rate limit errors
async def handle_rate_limit(request: Request, exc: RateLimitError) -> JSONResponse:
    """Return a friendly error when the LLM provider rate limits us."""
    logger.warning(f"Rate limited by LLM provider: {exc}")
    return JSONResponse(
        status_code=429,                                   # too many requests
        content={
            "error": "rate_limited",
            "message": "AI service is temporarily overloaded. Please retry in a few seconds.",
            "retry_after": 5,
        },
    )


@app.exception_handler(APIConnectionError)                 # OpenAI connection errors
async def handle_connection_error(request: Request, exc: APIConnectionError) -> JSONResponse:
    """Handle cases where we can't reach the LLM provider."""
    logger.error(f"Cannot connect to LLM provider: {exc}")
    return JSONResponse(
        status_code=503,                                   # service unavailable
        content={
            "error": "service_unavailable",
            "message": "AI service is currently unreachable. Please try again later.",
        },
    )


@app.exception_handler(APITimeoutError)                    # OpenAI timeout errors
async def handle_timeout(request: Request, exc: APITimeoutError) -> JSONResponse:
    """Handle LLM request timeouts."""
    logger.error(f"LLM request timed out: {exc}")
    return JSONResponse(
        status_code=504,                                   # gateway timeout
        content={
            "error": "timeout",
            "message": "AI request took too long. Try a shorter prompt or simpler task.",
        },
    )


# --- Core Endpoints ---

@app.get("/health")                                        # health check endpoint
async def health_check() -> dict:
    """
    Health check endpoint for monitoring and orchestrators.

    Returns service status and basic stats. Used by Docker HEALTHCHECK,
    load balancers, and Kubernetes readiness probes.
    """
    usage_summary = llm_service.usage.get_summary() if llm_service else {}
    return {
        "status": "healthy",                               # the app is running
        "services": {
            "llm": "connected" if llm_service else "disconnected",
            "rag": "connected" if rag_service else "disconnected",
        },
        "usage": usage_summary,                            # current session usage stats
    }


@app.get("/")                                              # root endpoint
async def root() -> dict:
    """Root endpoint — returns API info and links to docs."""
    return {
        "name": "AI Chat & RAG API",
        "version": "1.0.0",
        "docs": "/docs",                                   # link to Swagger UI
        "health": "/health",                               # link to health check
        "endpoints": {
            "chat": "/chat",
            "chat_stream": "/chat/stream",
            "chat_structured": "/chat/structured",
            "rag_query": "/rag/query",
            "rag_query_stream": "/rag/query/stream",
            "rag_documents": "/rag/documents",
        },
    }


# --- Mount Routers ---

app.include_router(chat.router)                            # mount /chat endpoints
app.include_router(rag.router)                             # mount /rag endpoints

logger.info("Routes registered:")
for route in app.routes:                                   # log all registered routes
    if hasattr(route, "methods"):
        logger.info(f"  {sorted(route.methods)} {route.path}")
