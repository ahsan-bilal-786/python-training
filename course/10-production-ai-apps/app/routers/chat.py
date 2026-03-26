"""
Chat Router — endpoints for AI chat, streaming, and structured output.

Provides three main endpoints:
  POST /chat           — basic chat completion
  POST /chat/stream    — streaming chat with Server-Sent Events
  POST /chat/structured — structured data extraction from text

JS analogy: This is like a separate Express Router file that you mount
with app.use('/chat', chatRouter). Same pattern, FastAPI syntax.
"""

import json                                                # JSON serialization for SSE events
import logging                                             # structured logging
from typing import AsyncGenerator                          # type hint for async generators

from fastapi import APIRouter, Depends, HTTPException      # router, dependency injection, errors
from fastapi.responses import StreamingResponse            # for SSE streaming
from pydantic import BaseModel, Field                      # request/response validation

from services.llm_service import LLMService                # our LLM abstraction

logger = logging.getLogger("ai_api.chat")                  # module-level logger

router = APIRouter(prefix="/chat", tags=["Chat"])          # create router with /chat prefix


# --- Request/Response Models ---

class ChatMessage(BaseModel):                              # a single message in a conversation
    """A single message in a conversation."""
    role: str = Field(                                     # who sent the message
        ..., description="Message role: system, user, or assistant",
    )
    content: str = Field(                                  # the message text
        ..., min_length=1, description="Message content",
    )


class ChatRequest(BaseModel):                              # request body for /chat
    """Request body for chat completion."""
    messages: list[ChatMessage] = Field(                   # full conversation history
        ..., min_length=1,
        description="Conversation messages (at least one required)",
    )
    model: str = Field(                                    # model choice
        default="gpt-4o-mini",
        description="LLM model to use",
    )
    temperature: float = Field(                            # sampling temperature
        default=0.7, ge=0.0, le=2.0,
        description="Sampling temperature (0=deterministic, 2=creative)",
    )
    max_tokens: int = Field(                               # max response length
        default=1000, ge=1, le=4096,
        description="Maximum tokens in response",
    )


class TokenUsage(BaseModel):                               # token usage breakdown
    """Token usage and cost for a single request."""
    prompt_tokens: int                                     # tokens in the input
    completion_tokens: int                                 # tokens in the output
    total_tokens: int                                      # sum of both
    cost_usd: float                                        # estimated cost in USD
    latency_ms: float                                      # request duration in milliseconds


class ChatResponse(BaseModel):                             # response body from /chat
    """Response from chat completion."""
    reply: str                                             # the AI's response text
    model: str                                             # which model generated it
    usage: TokenUsage                                      # token usage and cost


class StreamChatRequest(BaseModel):                        # request body for /chat/stream
    """Request body for streaming chat."""
    messages: list[ChatMessage] = Field(                   # conversation history
        ..., min_length=1,
    )
    model: str = Field(default="gpt-4o-mini")              # model choice
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)  # temperature
    max_tokens: int = Field(default=1000, ge=1, le=4096)  # max response length


class StructuredRequest(BaseModel):                        # request for structured extraction
    """Request body for structured data extraction."""
    text: str = Field(                                     # text to extract from
        ..., min_length=10,
        description="Text to extract structured data from",
    )
    fields: list[str] = Field(                             # which fields to extract
        ..., min_length=1,
        description="Fields to extract (e.g. ['name', 'email', 'company'])",
    )
    model: str = Field(default="gpt-4o-mini")              # model choice


class StructuredResponse(BaseModel):                       # response from structured extraction
    """Response from structured data extraction."""
    extracted: dict                                        # the extracted key-value pairs
    confidence: str                                        # high, medium, or low
    usage: TokenUsage                                      # token usage and cost


# --- Dependency ---

def get_llm_service() -> LLMService:                       # dependency placeholder — overridden in main.py
    """Get the LLM service instance. Overridden via dependency_overrides in main.py."""
    raise RuntimeError("LLMService not initialized — check app lifespan")  # should never hit this


# --- Endpoints ---

@router.post("", response_model=ChatResponse)             # POST /chat
async def chat(                                            # basic chat completion endpoint
    request: ChatRequest,                                  # validated request body
    llm: LLMService = Depends(get_llm_service),            # injected LLM service
) -> ChatResponse:
    """
    Send a chat message and get an AI response.

    Accepts a full conversation history (messages array) and returns
    the AI's response with token usage and cost tracking.
    """
    try:
        messages = [m.model_dump() for m in request.messages]  # convert Pydantic models to dicts
        result = llm.chat(                                 # call the LLM service
            messages=messages,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            endpoint="/chat",
        )
        usage = result["usage"]                            # extract the usage record
        return ChatResponse(                               # build the response
            reply=result["reply"],
            model=result["model"],
            usage=TokenUsage(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                cost_usd=usage.cost_usd,
                latency_ms=usage.latency_ms,
            ),
        )
    except ValueError as e:                                # invalid model or provider error
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:                                 # unexpected errors
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during chat completion")


@router.post("/stream")                                    # POST /chat/stream
async def stream_chat(                                     # streaming chat endpoint
    request: StreamChatRequest,                            # validated request body
    llm: LLMService = Depends(get_llm_service),            # injected LLM service
) -> StreamingResponse:
    """
    Stream chat responses token-by-token via Server-Sent Events (SSE).

    Each token is sent as a JSON SSE event: `data: {"type": "token", "content": "..."}`
    The stream ends with `data: [DONE]`.
    """
    async def event_generator() -> AsyncGenerator[str, None]:  # async generator for SSE
        """Generate SSE events from LLM streaming response."""
        try:
            messages = [m.model_dump() for m in request.messages]  # convert to dicts
            for token in llm.stream_chat(                  # iterate over streamed tokens
                messages=messages,
                model=request.model,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            ):
                event = json.dumps({"type": "token", "content": token})  # wrap token in JSON
                yield f"data: {event}\n\n"                 # SSE format
        except Exception as e:                             # handle errors mid-stream
            logger.error(f"Stream error: {e}")
            error_event = json.dumps({"type": "error", "message": str(e)})
            yield f"data: {error_event}\n\n"               # send error to client
        finally:
            yield "data: [DONE]\n\n"                       # always send done signal

    return StreamingResponse(                              # return the streaming response
        event_generator(),                                 # the async generator
        media_type="text/event-stream",                    # SSE content type
        headers={                                          # SSE-required headers
            "Cache-Control": "no-cache",                   # don't cache the stream
            "Connection": "keep-alive",                    # keep connection open
            "X-Accel-Buffering": "no",                     # disable nginx buffering
        },
    )


@router.post("/structured", response_model=StructuredResponse)  # POST /chat/structured
async def structured_output(                               # structured extraction endpoint
    request: StructuredRequest,                            # validated request body
    llm: LLMService = Depends(get_llm_service),            # injected LLM service
) -> StructuredResponse:
    """
    Extract structured data from text.

    Provide text and a list of fields to extract. Returns a JSON object
    with the extracted values and a confidence score.
    """
    try:
        result = llm.extract_structured(                   # call the extraction method
            text=request.text,
            fields=request.fields,
            model=request.model,
            endpoint="/chat/structured",
        )
        usage = result["usage"]                            # extract usage record
        return StructuredResponse(                         # build the response
            extracted=result["extracted"],
            confidence=result["confidence"],
            usage=TokenUsage(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                cost_usd=usage.cost_usd,
                latency_ms=usage.latency_ms,
            ),
        )
    except ValueError as e:                                # invalid request
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:                                 # unexpected errors
        logger.error(f"Structured extraction error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during extraction")
