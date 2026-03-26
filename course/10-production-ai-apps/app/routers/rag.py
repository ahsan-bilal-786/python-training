"""
RAG Router — endpoints for document management and RAG question answering.

Provides document CRUD and two query modes:
  POST   /rag/query           — RAG question answering with sources
  POST   /rag/query/stream    — streaming RAG with SSE
  POST   /rag/documents       — upload documents to the knowledge base
  GET    /rag/documents       — list all documents
  DELETE /rag/documents/{id}  — remove a document

JS analogy: This is like an Express Router for a documents API combined
with a search endpoint — think of it as a mini Elasticsearch + LLM hybrid.
"""

import json                                                # JSON serialization for SSE events
import logging                                             # structured logging
from typing import Any, AsyncGenerator                     # type hints

from fastapi import APIRouter, Depends, HTTPException      # router, DI, error handling
from fastapi.responses import StreamingResponse            # for SSE streaming
from pydantic import BaseModel, Field                      # request/response validation

from services.rag_service import RAGService                # our RAG service

logger = logging.getLogger("ai_api.rag")                   # module-level logger

router = APIRouter(prefix="/rag", tags=["RAG"])            # create router with /rag prefix


# --- Request/Response Models ---

class DocumentInput(BaseModel):                            # a single document to add
    """A document to add to the knowledge base."""
    text: str = Field(                                     # the document content
        ..., min_length=10,
        description="Document text content",
    )
    title: str = Field(                                    # document title for display
        default="Untitled",
        description="Document title",
    )


class AddDocumentsRequest(BaseModel):                      # request to add documents
    """Request to add one or more documents to the knowledge base."""
    documents: list[DocumentInput] = Field(                # list of documents
        ..., min_length=1,
        description="Documents to add (at least one)",
    )


class AddDocumentsResponse(BaseModel):                     # response after adding documents
    """Response after adding documents."""
    added: list[dict[str, Any]]                            # metadata for each added document
    total_chunks: int                                      # total chunks created across all docs


class DocumentInfo(BaseModel):                             # info about a stored document
    """Information about a document in the knowledge base."""
    doc_id: str                                            # unique document identifier
    title: str                                             # document title
    chunks: int                                            # number of chunks in the vector store


class ListDocumentsResponse(BaseModel):                    # response for listing documents
    """Response listing all documents in the knowledge base."""
    documents: list[DocumentInfo]                          # all documents
    total: int                                             # total document count


class DeleteDocumentResponse(BaseModel):                   # response after deletion
    """Response after deleting a document."""
    deleted: bool                                          # whether deletion succeeded
    doc_id: str                                            # the document that was deleted
    chunks_removed: int = 0                                # how many chunks were removed
    message: str = ""                                      # status message


class SourceChunk(BaseModel):                              # a retrieved source chunk
    """A source chunk retrieved during RAG."""
    id: str                                                # chunk identifier
    text: str                                              # chunk text content
    title: str = ""                                        # parent document title
    score: float                                           # relevance score


class RAGQueryRequest(BaseModel):                          # request for RAG query
    """Request for RAG question answering."""
    question: str = Field(                                 # the user's question
        ..., min_length=3,
        description="The question to answer",
    )
    top_k: int = Field(                                    # number of chunks to retrieve
        default=3, ge=1, le=10,
        description="Number of source chunks to retrieve",
    )
    model: str = Field(                                    # LLM model override
        default="gpt-4o-mini",
        description="LLM model for answer generation",
    )


class RAGQueryResponse(BaseModel):                         # response from RAG query
    """Response from RAG question answering."""
    answer: str                                            # the generated answer
    sources: list[SourceChunk]                             # retrieved source chunks


# --- Dependency ---

def get_rag_service() -> RAGService:                       # dependency placeholder — overridden in main.py
    """Get the RAG service instance. Overridden via dependency_overrides in main.py."""
    raise RuntimeError("RAGService not initialized — check app lifespan")


# --- Endpoints ---

@router.post("/query", response_model=RAGQueryResponse)    # POST /rag/query
async def rag_query(                                       # RAG question answering endpoint
    request: RAGQueryRequest,                              # validated request body
    rag: RAGService = Depends(get_rag_service),            # injected RAG service
) -> RAGQueryResponse:
    """
    Answer a question using RAG (Retrieval-Augmented Generation).

    Retrieves relevant document chunks from the knowledge base and
    generates an answer grounded in those sources.
    """
    try:
        result = rag.query(                                # call the RAG service
            question=request.question,
            top_k=request.top_k,
            model=request.model,
        )
        sources = [                                        # format sources for the response
            SourceChunk(
                id=s["id"],
                text=s["text"],
                title=s["metadata"].get("title", ""),
                score=s["score"],
            )
            for s in result["sources"]
        ]
        return RAGQueryResponse(                           # return the answer with sources
            answer=result["answer"],
            sources=sources,
        )
    except Exception as e:                                 # handle errors
        logger.error(f"RAG query error: {e}")
        raise HTTPException(status_code=500, detail="Error during RAG query")


@router.post("/query/stream")                              # POST /rag/query/stream
async def rag_query_stream(                                # streaming RAG endpoint
    request: RAGQueryRequest,                              # validated request body
    rag: RAGService = Depends(get_rag_service),            # injected RAG service
) -> StreamingResponse:
    """
    Stream a RAG answer via Server-Sent Events.

    First sends a 'sources' event with retrieved chunks, then streams
    answer tokens one at a time. Ends with [DONE].
    """
    async def event_generator() -> AsyncGenerator[str, None]:  # async generator for SSE
        """Generate SSE events from RAG streaming response."""
        try:
            for event in rag.stream_query(                 # iterate over RAG events
                question=request.question,
                top_k=request.top_k,
                model=request.model,
            ):
                if event["type"] == "sources":             # sources event
                    sources_data = [                        # format sources for the client
                        {
                            "id": s["id"],
                            "text": s["text"][:200],       # truncate text for SSE payload size
                            "title": s["metadata"].get("title", ""),
                            "score": s["score"],
                        }
                        for s in event["sources"]
                    ]
                    sse_event = json.dumps({"type": "sources", "sources": sources_data})
                    yield f"data: {sse_event}\n\n"         # send sources event
                elif event["type"] == "token":             # token event
                    sse_event = json.dumps({"type": "token", "content": event["content"]})
                    yield f"data: {sse_event}\n\n"         # send token event
        except Exception as e:                             # handle errors mid-stream
            logger.error(f"RAG stream error: {e}")
            error_event = json.dumps({"type": "error", "message": str(e)})
            yield f"data: {error_event}\n\n"
        finally:
            yield "data: [DONE]\n\n"                       # always send done signal

    return StreamingResponse(                              # return the streaming response
        event_generator(),
        media_type="text/event-stream",                    # SSE content type
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/documents", response_model=AddDocumentsResponse)  # POST /rag/documents
async def add_documents(                                   # document upload endpoint
    request: AddDocumentsRequest,                          # validated request body
    rag: RAGService = Depends(get_rag_service),            # injected RAG service
) -> AddDocumentsResponse:
    """
    Add documents to the knowledge base.

    Documents are chunked, embedded, and stored in the vector database
    for retrieval during RAG queries.
    """
    try:
        docs = [d.model_dump() for d in request.documents]  # convert Pydantic models to dicts
        results = rag.add_documents(docs)                  # add to the knowledge base
        total_chunks = sum(r["chunks"] for r in results)   # count total chunks created
        logger.info(f"Added {len(results)} documents ({total_chunks} chunks)")
        return AddDocumentsResponse(                       # return the ingestion summary
            added=results,
            total_chunks=total_chunks,
        )
    except Exception as e:                                 # handle errors
        logger.error(f"Document upload error: {e}")
        raise HTTPException(status_code=500, detail="Error adding documents")


@router.get("/documents", response_model=ListDocumentsResponse)  # GET /rag/documents
async def list_documents(                                  # list documents endpoint
    rag: RAGService = Depends(get_rag_service),            # injected RAG service
) -> ListDocumentsResponse:
    """List all documents in the knowledge base."""
    try:
        docs = rag.list_documents()                        # get all documents
        return ListDocumentsResponse(                      # return the document list
            documents=[DocumentInfo(**d) for d in docs],   # convert to Pydantic models
            total=len(docs),
        )
    except Exception as e:                                 # handle errors
        logger.error(f"List documents error: {e}")
        raise HTTPException(status_code=500, detail="Error listing documents")


@router.delete("/documents/{doc_id}", response_model=DeleteDocumentResponse)  # DELETE /rag/documents/{id}
async def delete_document(                                 # document deletion endpoint
    doc_id: str,                                           # path parameter: document ID to delete
    rag: RAGService = Depends(get_rag_service),            # injected RAG service
) -> DeleteDocumentResponse:
    """Delete a document and all its chunks from the knowledge base."""
    try:
        result = rag.delete_document(doc_id)               # delete from the knowledge base
        if not result["deleted"]:                          # document not found
            raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")
        return DeleteDocumentResponse(                     # return deletion confirmation
            deleted=True,
            doc_id=doc_id,
            chunks_removed=result["chunks_removed"],
            message=f"Document {doc_id} deleted successfully",
        )
    except HTTPException:                                  # re-raise HTTP exceptions
        raise
    except Exception as e:                                 # handle other errors
        logger.error(f"Delete document error: {e}")
        raise HTTPException(status_code=500, detail="Error deleting document")
