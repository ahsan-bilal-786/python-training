"""
RAG Service — Retrieval-Augmented Generation with ChromaDB and LLM.

Handles document ingestion (chunking + embedding), semantic retrieval,
and grounded answer generation. This is the RAG pipeline from Module 08
packaged as a production service.

JS analogy: Think of this as a service class that manages a search index
(like Elasticsearch) and combines search results with LLM generation.
"""

import uuid                                                # generate unique document IDs
import json                                                # JSON serialization
import logging                                             # structured logging
from typing import Any, Generator                          # type hints
from dataclasses import dataclass                          # clean data structures

import chromadb                                            # vector database for semantic search
from chromadb.config import Settings as ChromaSettings      # ChromaDB configuration

from services.llm_service import LLMService                # our LLM abstraction layer

logger = logging.getLogger("ai_api.rag")                   # module-level logger for RAG operations


@dataclass
class DocumentChunk:                                       # represents a piece of a document
    """A chunk of text from a document, with metadata."""
    id: str                                                # unique chunk identifier
    text: str                                              # the chunk text content
    metadata: dict[str, Any]                               # source info (doc_id, title, chunk_index, etc.)


@dataclass
class RetrievedChunk:                                      # a chunk returned from vector search
    """A document chunk with its relevance score from retrieval."""
    id: str                                                # chunk identifier
    text: str                                              # the chunk text
    metadata: dict[str, Any]                               # source metadata
    score: float                                           # relevance score (higher = more relevant)


class RAGService:                                          # main RAG service class
    """
    RAG service using ChromaDB for retrieval and LLMService for generation.

    Provides document management (add, list, delete) and question answering
    (query, stream_query) with source attribution.
    """

    def __init__(                                          # initialize with LLM service and ChromaDB
        self,
        llm_service: LLMService,                           # the LLM service for generation
        collection_name: str = "documents",                # ChromaDB collection name
        chroma_host: str | None = None,                    # remote ChromaDB host (None = local)
        chroma_port: int = 8000,                           # remote ChromaDB port
        chunk_size: int = 500,                             # characters per chunk
        chunk_overlap: int = 50,                           # overlap between chunks for context
    ) -> None:
        """Initialize RAG service with ChromaDB and LLM."""
        self.llm_service = llm_service                     # store reference to LLM service
        self.chunk_size = chunk_size                        # how big each text chunk is
        self.chunk_overlap = chunk_overlap                  # overlap to preserve context between chunks

        if chroma_host:                                    # connect to remote ChromaDB server
            self.chroma_client = chromadb.HttpClient(      # HTTP client for remote ChromaDB
                host=chroma_host,                          # server hostname
                port=chroma_port,                          # server port
                settings=ChromaSettings(anonymized_telemetry=False),  # disable telemetry
            )
            logger.info(f"Connected to ChromaDB at {chroma_host}:{chroma_port}")
        else:                                              # use local in-memory ChromaDB
            self.chroma_client = chromadb.Client(          # ephemeral in-memory client
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            logger.info("Using local in-memory ChromaDB")

        self.collection = self.chroma_client.get_or_create_collection(  # create or reuse collection
            name=collection_name,                          # collection name (like a table)
            metadata={"hnsw:space": "cosine"},             # use cosine similarity for search
        )
        logger.info(f"RAG collection '{collection_name}' ready ({self.collection.count()} chunks)")

    def _chunk_text(                                       # split text into overlapping chunks
        self,
        text: str,                                         # the full document text
        doc_id: str,                                       # parent document ID
        title: str = "",                                   # document title for metadata
    ) -> list[DocumentChunk]:                              # returns list of chunks
        """Split text into overlapping chunks for embedding."""
        chunks: list[DocumentChunk] = []                   # accumulator for chunks
        start = 0                                          # current position in text
        chunk_index = 0                                    # chunk counter
        while start < len(text):                           # iterate through the text
            end = start + self.chunk_size                  # calculate chunk end position
            chunk_text = text[start:end].strip()           # extract and trim the chunk
            if chunk_text:                                 # skip empty chunks
                chunk_id = f"{doc_id}_chunk_{chunk_index}"  # unique ID for this chunk
                chunks.append(DocumentChunk(               # create the chunk object
                    id=chunk_id,
                    text=chunk_text,
                    metadata={                             # attach source metadata
                        "doc_id": doc_id,                  # which document this came from
                        "title": title,                    # document title
                        "chunk_index": chunk_index,        # position in the document
                        "char_start": start,               # character offset start
                        "char_end": min(end, len(text)),   # character offset end
                    },
                ))
                chunk_index += 1                           # increment chunk counter
            start += self.chunk_size - self.chunk_overlap  # advance with overlap
        logger.debug(f"Chunked document '{title}' into {len(chunks)} chunks")
        return chunks                                      # return all chunks

    def add_documents(                                     # ingest documents into the knowledge base
        self,
        documents: list[dict[str, str]],                   # list of {text, title} dicts
    ) -> list[dict[str, Any]]:                             # returns metadata about ingested docs
        """
        Add documents to the knowledge base.

        Each document is chunked, embedded (by ChromaDB's default model),
        and stored in the vector database for retrieval.
        """
        results: list[dict[str, Any]] = []                 # track what was ingested
        for doc in documents:                              # process each document
            doc_id = str(uuid.uuid4())                     # generate unique document ID
            title = doc.get("title", "Untitled")           # get title or default
            text = doc["text"]                             # the document content
            chunks = self._chunk_text(text, doc_id, title)  # split into chunks

            if not chunks:                                 # skip if no valid chunks
                logger.warning(f"Document '{title}' produced no chunks — skipping")
                continue

            self.collection.add(                           # add chunks to ChromaDB
                ids=[c.id for c in chunks],                # unique IDs for each chunk
                documents=[c.text for c in chunks],        # the text content (ChromaDB embeds these)
                metadatas=[c.metadata for c in chunks],    # metadata for filtering and attribution
            )
            result = {                                     # build the result record
                "doc_id": doc_id,                          # the assigned document ID
                "title": title,                            # document title
                "chunks": len(chunks),                     # how many chunks were created
                "characters": len(text),                   # total character count
            }
            results.append(result)                         # add to results list
            logger.info(f"Ingested document '{title}': {len(chunks)} chunks, {len(text)} chars")

        return results                                     # return ingestion summary

    def query(                                             # RAG question answering
        self,
        question: str,                                     # the user's question
        top_k: int = 3,                                    # number of chunks to retrieve
        model: str | None = None,                          # LLM model override
    ) -> dict[str, Any]:                                   # returns {answer, sources, usage}
        """
        Answer a question using RAG: retrieve relevant chunks, then generate.

        Returns a dict with 'answer' (str), 'sources' (list of chunks), and 'usage'.
        """
        results = self.collection.query(                   # search the vector database
            query_texts=[question],                        # embed and search the question
            n_results=top_k,                               # how many results to return
        )
        sources: list[dict[str, Any]] = []                 # build source list for attribution
        for i in range(len(results["ids"][0])):            # iterate over retrieved chunks
            sources.append({                               # create a source record
                "id": results["ids"][0][i],                # chunk ID
                "text": results["documents"][0][i],        # chunk text
                "metadata": results["metadatas"][0][i],    # chunk metadata (doc_id, title, etc.)
                "score": round(1 - results["distances"][0][i], 4),  # convert distance to similarity
            })

        if not sources:                                    # no relevant documents found
            return {
                "answer": "I don't have enough information to answer that question.",
                "sources": [],
                "usage": None,
            }

        context = "\n\n".join(                             # build context from retrieved chunks
            f"[Source: {s['metadata'].get('title', 'Unknown')}]\n{s['text']}"
            for s in sources
        )
        messages = [                                       # build the RAG prompt
            {
                "role": "system",
                "content": (
                    "Answer the question based on the provided context. "
                    "Cite your sources by referencing the source titles. "
                    "If the context doesn't contain enough information, say so.\n\n"
                    f"Context:\n{context}"
                ),
            },
            {"role": "user", "content": question},         # the user's question
        ]
        result = self.llm_service.chat(                    # generate the answer
            messages=messages,
            model=model,
            temperature=0.3,                               # low temperature for factual answers
            endpoint="/rag/query",
        )
        return {                                           # return the complete RAG response
            "answer": result["reply"],                     # the generated answer
            "sources": sources,                            # the retrieved source chunks
            "usage": result["usage"],                      # token usage and cost
        }

    def stream_query(                                      # streaming RAG question answering
        self,
        question: str,                                     # the user's question
        top_k: int = 3,                                    # number of chunks to retrieve
        model: str | None = None,                          # LLM model override
    ) -> Generator[dict[str, Any], None, None]:            # yields event dicts
        """
        Stream a RAG answer: yield sources first, then stream answer tokens.

        Yields dicts with 'type' key: 'sources' (once) then 'token' (many times).
        """
        results = self.collection.query(                   # retrieve relevant chunks
            query_texts=[question],
            n_results=top_k,
        )
        sources: list[dict[str, Any]] = []                 # build source list
        for i in range(len(results["ids"][0])):
            sources.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": round(1 - results["distances"][0][i], 4),
            })

        yield {"type": "sources", "sources": sources}      # send sources as the first event

        if not sources:                                    # no documents found
            yield {"type": "token", "content": "I don't have enough information to answer that question."}
            return

        context = "\n\n".join(                             # build context for the prompt
            f"[Source: {s['metadata'].get('title', 'Unknown')}]\n{s['text']}"
            for s in sources
        )
        messages = [                                       # RAG prompt with context
            {
                "role": "system",
                "content": (
                    "Answer the question based on the provided context. "
                    "Cite your sources by referencing the source titles. "
                    "If the context doesn't contain enough information, say so.\n\n"
                    f"Context:\n{context}"
                ),
            },
            {"role": "user", "content": question},
        ]
        for token in self.llm_service.stream_chat(         # stream the answer tokens
            messages=messages,
            model=model,
            temperature=0.3,
        ):
            yield {"type": "token", "content": token}      # yield each token as an event

    def list_documents(self) -> list[dict[str, Any]]:      # list all documents in the knowledge base
        """List all documents in the knowledge base with metadata."""
        all_data = self.collection.get()                   # get everything from ChromaDB
        docs: dict[str, dict[str, Any]] = {}               # group chunks by document ID

        for i, meta in enumerate(all_data["metadatas"]):   # iterate over all chunks
            doc_id = meta.get("doc_id", "unknown")         # get the parent document ID
            if doc_id not in docs:                         # first chunk of this document
                docs[doc_id] = {                           # initialize document record
                    "doc_id": doc_id,
                    "title": meta.get("title", "Untitled"),
                    "chunks": 0,                           # will count chunks
                }
            docs[doc_id]["chunks"] += 1                    # increment chunk count

        return list(docs.values())                         # return as a list

    def delete_document(self, doc_id: str) -> dict[str, Any]:  # remove a document
        """Delete a document and all its chunks from the knowledge base."""
        all_data = self.collection.get(                    # find chunks belonging to this document
            where={"doc_id": doc_id},                      # filter by document ID
        )
        if not all_data["ids"]:                            # no chunks found
            return {"deleted": False, "message": f"Document {doc_id} not found"}

        self.collection.delete(ids=all_data["ids"])        # delete all chunks
        logger.info(f"Deleted document {doc_id}: {len(all_data['ids'])} chunks removed")
        return {                                           # return deletion summary
            "deleted": True,
            "doc_id": doc_id,
            "chunks_removed": len(all_data["ids"]),
        }
