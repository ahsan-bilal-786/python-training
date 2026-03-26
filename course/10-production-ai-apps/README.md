# Module 10: Production AI Apps (Capstone)

You've learned Python, data, ML, NLP, LLMs, prompting, embeddings, vectors, RAG, and agents. Now you ship it. This capstone module takes everything from Modules 01-09 and packages it into a real, deployable, full-stack AI application. You'll build a production API with chat, RAG, and agent endpoints — the kind of thing that powers real AI products.

**Duration**: 4-5 days
**Prerequisites**: [Module 09 — AI Agents](../09-ai-agents/)

## What You'll Learn

1. Build AI-powered APIs with FastAPI — Python's Express.js with automatic docs, type validation, and async built-in
2. Stream LLM responses to clients with Server-Sent Events (SSE)
3. Structure a production AI codebase — routers, services, dependency injection
4. Handle errors, rate limiting, caching, and cost tracking for LLM calls
5. Dockerize and deploy your AI application to the cloud
6. Tie together every skill from the course into one cohesive project

## Why FastAPI?

> FastAPI is Python's Express.js but with automatic docs, type validation, and async built-in. If you know Express, you'll feel right at home.

This is where your JS backend skills **directly transfer**. You already know routing, middleware, request/response handling, CORS, and API design from Express.js and Next.js. FastAPI uses the same concepts with different syntax. The biggest difference? FastAPI generates OpenAPI/Swagger docs automatically from your type hints — something you had to set up manually with express-swagger or tsoa.

```
Express.js                          FastAPI
──────────────────                  ──────────────────
app.get('/chat', handler)    →      @app.post("/chat")
express.json() middleware    →      Pydantic models (automatic)
Joi/Zod validation           →      Pydantic (built-in)
Swagger setup (manual)       →      /docs (automatic)
async/await                  →      async/await (same!)
app.listen(3000)             →      uvicorn app:app --port 8000
```

## Notebooks

| # | Notebook | What You'll Build |
|---|----------|-------------------|
| 1 | [FastAPI AI App](./01_fastapi_ai_app.ipynb) | AI-powered API with chat, summarize, and extract endpoints |
| 2 | [Streaming Responses](./02_streaming_responses.ipynb) | Real-time SSE streaming for LLM and RAG responses |
| 3 | [Deployment](./03_deployment.ipynb) | Docker, config management, logging, and cloud deployment |

## The Application

The `app/` directory contains a complete, production-ready FastAPI application that you'll build across the notebooks and can deploy as-is:

```
app/
├── main.py                  # FastAPI app setup, CORS, lifespan, error handling
├── requirements.txt         # Minimal dependencies for the app
├── routers/
│   ├── chat.py              # /chat endpoints (basic, streaming, structured)
│   └── rag.py               # /rag endpoints (query, streaming, documents)
└── services/
    ├── llm_service.py       # LLM abstraction (OpenAI + Anthropic, streaming, cost tracking)
    └── rag_service.py       # RAG service (ChromaDB, chunking, source tracking)
```

```python
# Run the app locally
cd course/10-production-ai-apps/app
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# Then visit http://localhost:8000/docs for interactive API docs
```

## Mini-Project: Full-Stack AI Application

By the end of this module you'll have a deployed application with:

- **Chat endpoint** — send messages, get AI responses (basic + streaming)
- **Structured output** — extract structured data from text using Pydantic models
- **RAG endpoint** — upload documents, ask questions grounded in your data
- **Streaming everywhere** — real-time token-by-token responses via SSE
- **Production infrastructure** — error handling, logging, rate limiting, Docker, cloud deployment
- **Interactive docs** — auto-generated Swagger UI at `/docs`

## External Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/) — excellent official docs with tutorials
- [Pydantic v2 Documentation](https://docs.pydantic.dev/) — data validation library FastAPI is built on
- [Uvicorn](https://www.uvicorn.org/) — ASGI server for running FastAPI
- [Server-Sent Events (MDN)](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events) — the SSE standard
- [Docker Documentation](https://docs.docker.com/) — containerization reference
- [Railway](https://railway.app/) — simple cloud deployment platform
- [Fly.io](https://fly.io/) — deploy containers globally

## Key Takeaways

- **FastAPI maps 1:1 to Express concepts** — routes, middleware, request/response, error handling. The syntax is different, the ideas are the same.
- **Pydantic is your TypeScript** — define models once, get validation, serialization, and documentation automatically.
- **Streaming is essential for LLM apps** — users expect to see tokens appear in real-time. SSE is the standard.
- **Separate routers and services** — keep your API layer thin, business logic in services. Same architecture you'd use in Express.
- **Production means more than working code** — error handling, logging, rate limiting, caching, monitoring, and deployment are what separate demos from products.
- **You are now a full-stack AI engineer** — you can go from idea to deployed AI application. That's the whole course.

---

## Congratulations! 🎓

You've completed the **AI Engineering Course for JavaScript Developers**.

You started as a JavaScript developer curious about AI. Now you can:

- **Write Python** fluently, leveraging your JS knowledge for fast learning
- **Work with data** using NumPy, Pandas, and visualization tools
- **Understand ML** — how models learn, train, and evaluate
- **Process text** with NLP techniques and Hugging Face models
- **Use LLMs** through OpenAI and Anthropic APIs with expert-level prompting
- **Build semantic search** with embeddings and vector databases
- **Create RAG apps** that answer questions from your own documents
- **Build AI agents** that reason and take actions with tools
- **Ship production AI** with FastAPI, streaming, Docker, and cloud deployment

### What to Build Next

| Project Idea | Skills Used |
|-------------|-------------|
| AI-powered code reviewer | LLMs + structured output + GitHub API |
| Customer support chatbot | RAG + streaming + conversation memory |
| Document intelligence platform | RAG + agents + multiple file formats |
| AI writing assistant | Streaming + prompt engineering + fine-tuning |
| Multi-agent research tool | Agents + web search + RAG + report generation |

### Keep Learning

- **Fine-tuning** — customize models for your specific use case
- **Evaluation** — build systematic eval pipelines for your AI systems
- **Multi-modal AI** — images, audio, video alongside text
- **Open-source models** — run LLMs locally with Ollama, vLLM, or Hugging Face
- **MLOps** — CI/CD for AI, model versioning, A/B testing

You have the foundation. Everything else is building on top of it. Go ship something amazing.
