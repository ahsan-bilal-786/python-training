"""
LLM Service — unified abstraction layer for OpenAI and Anthropic.

Provides a single interface for chat completions, streaming, structured output,
and cost tracking across multiple LLM providers. This is the core AI service
that all endpoints use.

JS analogy: This is like creating an API client wrapper class in Node.js that
normalizes responses from different providers behind a single interface.
"""

import json                                                # parse JSON for structured output
import time                                                # track request latency
import logging                                             # structured logging
from typing import AsyncGenerator, Any                     # type hints for generators and flexible types
from dataclasses import dataclass, field                   # clean data classes for tracking
from enum import Enum                                      # enumeration for provider names

from openai import OpenAI                                  # OpenAI SDK client

logger = logging.getLogger("ai_api.llm")                   # module-level logger for LLM operations


class Provider(str, Enum):                                 # supported LLM providers
    """Supported LLM providers."""
    OPENAI = "openai"                                      # OpenAI (GPT models)
    ANTHROPIC = "anthropic"                                # Anthropic (Claude models)


# pricing per 1M tokens — used for cost estimation
MODEL_PRICING: dict[str, dict[str, float]] = {             # model_name → {input_cost, output_cost}
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},       # cheapest GPT-4 class model
    "gpt-4o": {"input": 2.50, "output": 10.00},           # most capable GPT-4 model
    "claude-sonnet-4-20250514": {"input": 3.00, "output": 15.00},  # Claude 3.5 Sonnet
    "claude-haiku-4-20250514": {"input": 0.25, "output": 1.25},    # Claude 3.5 Haiku (fast + cheap)
}


@dataclass
class UsageRecord:                                         # single request usage tracking
    """Records token usage and cost for a single LLM request."""
    model: str                                             # which model was used
    provider: str                                          # which provider (openai/anthropic)
    prompt_tokens: int                                     # tokens in the input
    completion_tokens: int                                 # tokens in the output
    total_tokens: int                                      # sum of input + output
    cost_usd: float                                        # estimated cost in USD
    latency_ms: float                                      # request duration in milliseconds
    endpoint: str = ""                                     # which API endpoint triggered this


@dataclass
class UsageTracker:                                        # aggregated usage tracking across requests
    """Tracks cumulative LLM usage and costs across all requests."""
    total_requests: int = 0                                # how many LLM calls total
    total_prompt_tokens: int = 0                           # cumulative input tokens
    total_completion_tokens: int = 0                       # cumulative output tokens
    total_cost_usd: float = 0.0                            # cumulative estimated cost
    records: list[UsageRecord] = field(default_factory=list)  # log of all individual requests

    def record(                                            # log one request's usage
        self,
        model: str,                                        # model name
        provider: str,                                     # provider name
        prompt_tokens: int,                                # input tokens
        completion_tokens: int,                            # output tokens
        latency_ms: float,                                 # how long the request took
        endpoint: str = "",                                # API endpoint name
    ) -> UsageRecord:                                      # returns the created record
        """Record token usage for a single request and update cumulative totals."""
        pricing = MODEL_PRICING.get(model, {"input": 0, "output": 0})  # look up pricing
        cost = (                                           # calculate cost from token counts
            (prompt_tokens / 1_000_000) * pricing["input"]  # input cost
            + (completion_tokens / 1_000_000) * pricing["output"]  # output cost
        )
        rec = UsageRecord(                                 # create the usage record
            model=model,
            provider=provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost_usd=round(cost, 6),
            latency_ms=round(latency_ms, 1),
            endpoint=endpoint,
        )
        self.total_requests += 1                           # increment request counter
        self.total_prompt_tokens += prompt_tokens           # accumulate input tokens
        self.total_completion_tokens += completion_tokens   # accumulate output tokens
        self.total_cost_usd += cost                        # accumulate cost
        self.records.append(rec)                           # store the record
        logger.info(                                       # log the usage for monitoring
            f"LLM call: model={model} tokens={rec.total_tokens} "
            f"cost=${rec.cost_usd:.4f} latency={latency_ms:.0f}ms"
        )
        return rec                                         # return for immediate use

    def get_summary(self) -> dict[str, Any]:               # get aggregate usage stats
        """Return a summary of all tracked usage."""
        return {
            "total_requests": self.total_requests,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_cost_usd": round(self.total_cost_usd, 4),
        }


class LLMService:                                          # main LLM service class
    """
    Unified LLM service supporting OpenAI and Anthropic.

    Provides chat(), stream_chat(), and extract_structured() methods
    with automatic cost tracking across all calls.
    """

    def __init__(                                          # initialize with API keys
        self,
        openai_api_key: str,                               # required — OpenAI is the default provider
        anthropic_api_key: str | None = None,              # optional — enables Anthropic support
        default_model: str = "gpt-4o-mini",                # default model for all calls
        default_temperature: float = 0.7,                  # default sampling temperature
    ) -> None:
        """Initialize LLM clients and usage tracker."""
        self.openai_client = OpenAI(api_key=openai_api_key)  # create OpenAI client
        self.anthropic_client = None                        # Anthropic client (if key provided)
        if anthropic_api_key:                              # only import if we have a key
            try:
                from anthropic import Anthropic            # lazy import to avoid hard dependency
                self.anthropic_client = Anthropic(api_key=anthropic_api_key)  # create Anthropic client
            except ImportError:                            # anthropic package not installed
                logger.warning("anthropic package not installed — Anthropic support disabled")
        self.default_model = default_model                 # store default model name
        self.default_temperature = default_temperature     # store default temperature
        self.usage = UsageTracker()                        # initialize the usage tracker
        logger.info(                                       # log initialization
            f"LLMService initialized: default_model={default_model}, "
            f"anthropic={'enabled' if self.anthropic_client else 'disabled'}"
        )

    def _detect_provider(self, model: str) -> Provider:    # figure out which provider to use
        """Detect the provider from the model name."""
        if model.startswith("claude"):                     # Claude models → Anthropic
            return Provider.ANTHROPIC
        return Provider.OPENAI                             # everything else → OpenAI

    def chat(                                              # synchronous chat completion
        self,
        messages: list[dict[str, str]],                    # conversation history
        model: str | None = None,                          # model override (uses default if None)
        temperature: float | None = None,                  # temperature override
        max_tokens: int = 1000,                            # maximum response length
        endpoint: str = "",                                # calling endpoint (for tracking)
    ) -> dict[str, Any]:                                   # returns {reply, model, usage}
        """
        Send a chat completion request and return the response with usage tracking.

        Returns a dict with 'reply' (str), 'model' (str), and 'usage' (UsageRecord).
        """
        model = model or self.default_model                # use default if not specified
        temperature = temperature if temperature is not None else self.default_temperature  # use default if not specified
        provider = self._detect_provider(model)            # determine which provider to call
        start = time.time()                                # start timing the request

        if provider == Provider.OPENAI:                    # OpenAI path
            response = self.openai_client.chat.completions.create(  # call OpenAI API
                model=model,                               # model name
                messages=messages,                         # full conversation
                temperature=temperature,                   # sampling temperature
                max_tokens=max_tokens,                     # max response tokens
            )
            reply = response.choices[0].message.content    # extract the response text
            prompt_tokens = response.usage.prompt_tokens   # input token count from API
            completion_tokens = response.usage.completion_tokens  # output token count from API

        elif provider == Provider.ANTHROPIC:               # Anthropic path
            if not self.anthropic_client:                  # check if Anthropic is available
                raise ValueError("Anthropic client not initialized — set ANTHROPIC_API_KEY")
            system_msg = None                              # extract system message if present
            chat_messages = []                             # non-system messages
            for msg in messages:                           # separate system from chat messages
                if msg["role"] == "system":                # system messages handled separately in Claude
                    system_msg = msg["content"]
                else:
                    chat_messages.append(msg)              # user/assistant messages
            kwargs: dict[str, Any] = {                     # build the API call kwargs
                "model": model,
                "messages": chat_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if system_msg:                                 # add system prompt if present
                kwargs["system"] = system_msg
            response = self.anthropic_client.messages.create(**kwargs)  # call Claude API
            reply = response.content[0].text               # extract response text
            prompt_tokens = response.usage.input_tokens    # Claude uses different field names
            completion_tokens = response.usage.output_tokens

        else:
            raise ValueError(f"Unsupported provider: {provider}")

        latency_ms = (time.time() - start) * 1000         # calculate latency in ms
        usage = self.usage.record(                         # track the usage
            model=model,
            provider=provider.value,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            endpoint=endpoint,
        )
        return {                                           # return structured response
            "reply": reply,                                # the AI's response text
            "model": model,                                # which model was used
            "usage": usage,                                # the usage record with cost
        }

    def stream_chat(                                       # streaming chat completion
        self,
        messages: list[dict[str, str]],                    # conversation history
        model: str | None = None,                          # model override
        temperature: float | None = None,                  # temperature override
        max_tokens: int = 1000,                            # max response length
    ) -> AsyncGenerator[str, None]:                        # yields token strings
        """
        Stream chat completion tokens as an async generator.

        Yields individual token strings. Tracks usage after streaming completes.
        Currently supports OpenAI streaming. Anthropic streaming uses a different
        pattern (context manager) — see the streaming notebook for details.
        """
        model = model or self.default_model                # use default if not specified
        temperature = temperature if temperature is not None else self.default_temperature
        provider = self._detect_provider(model)            # determine provider
        start = time.time()                                # start timing

        if provider == Provider.OPENAI:                    # OpenAI streaming
            stream = self.openai_client.chat.completions.create(  # start streaming
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,                               # enable streaming mode
                stream_options={"include_usage": True},    # get token counts in final chunk
            )
            usage_data = None                              # will capture usage from final chunk
            for chunk in stream:                           # iterate over streaming chunks
                if chunk.choices and chunk.choices[0].delta.content:  # has text content
                    yield chunk.choices[0].delta.content    # yield the token
                if chunk.usage:                            # final chunk contains usage stats
                    usage_data = chunk.usage               # capture for tracking
            latency_ms = (time.time() - start) * 1000     # calculate total latency
            if usage_data:                                 # record usage if available
                self.usage.record(
                    model=model,
                    provider=provider.value,
                    prompt_tokens=usage_data.prompt_tokens,
                    completion_tokens=usage_data.completion_tokens,
                    latency_ms=latency_ms,
                    endpoint="/stream",
                )
        else:
            raise ValueError(f"Streaming not implemented for provider: {provider}")

    def extract_structured(                                # structured data extraction
        self,
        text: str,                                         # text to extract from
        fields: list[str],                                 # fields to extract
        model: str | None = None,                          # model override
        endpoint: str = "",                                # calling endpoint
    ) -> dict[str, Any]:                                   # returns {extracted, confidence, usage}
        """
        Extract structured data from text using the LLM.

        Sends a prompt instructing the LLM to extract specific fields as JSON.
        Returns a dict with 'extracted' (dict), 'confidence' (str), and 'usage' (UsageRecord).
        """
        model = model or self.default_model                # use default if not specified
        fields_str = ", ".join(fields)                     # format fields for the prompt
        messages = [                                       # build the extraction prompt
            {
                "role": "system",
                "content": (
                    f"Extract the following fields from the text: {fields_str}. "
                    "Return a JSON object with these fields as keys. "
                    "If a field is not found, set its value to null."
                ),
            },
            {"role": "user", "content": text},             # the text to extract from
        ]
        start = time.time()                                # start timing
        response = self.openai_client.chat.completions.create(  # use OpenAI for structured output
            model=model,
            messages=messages,
            temperature=0.0,                               # zero temperature for deterministic extraction
            response_format={"type": "json_object"},       # force JSON output
        )
        latency_ms = (time.time() - start) * 1000         # calculate latency
        reply = response.choices[0].message.content        # get the JSON string
        extracted = json.loads(reply)                       # parse JSON to dict
        found = sum(1 for v in extracted.values() if v is not None)  # count non-null fields
        total = len(fields)                                # total requested fields
        confidence = (                                     # assess extraction confidence
            "high" if found == total                        # all fields found
            else "medium" if found > total / 2             # most fields found
            else "low"                                     # few fields found
        )
        usage = self.usage.record(                         # track the usage
            model=model,
            provider="openai",
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            latency_ms=latency_ms,
            endpoint=endpoint,
        )
        return {                                           # return structured result
            "extracted": extracted,                         # the key-value pairs
            "confidence": confidence,                      # how many fields were found
            "usage": usage,                                # cost and token tracking
        }
