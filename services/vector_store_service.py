import os
import logging
from typing import Dict, Any

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

logger = logging.getLogger(__name__)


class VectorStoreService:
    """Pinecone-backed vector store for artist biographical context."""

    def __init__(self, index_name: str = "artist-info"):
        api_key = os.environ["PINECONE_API_KEY"]
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        self.pinecone = Pinecone(api_key=api_key)
        self.index_name = index_name
        self.embeddings = OllamaEmbeddings(
            model="nomic-embed-text", base_url=base_url
        )

        if self.index_name not in self.pinecone.list_indexes().names():
            self.pinecone.create_index(
                name=self.index_name,
                dimension=768,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            logger.info("Pinecone index '%s' created.", self.index_name)

        self.vector_store = PineconeVectorStore.from_existing_index(
            self.index_name, self.embeddings
        )
        logger.info("VectorStoreService initialised (index=%s).", self.index_name)

    def upsert_artist_info(self, artist_name: str, artist_info: Dict[str, Any]) -> None:
        """Chunk and embed artist information into the vector store."""
        logger.info("Upserting context for: %s", artist_name)
        if not artist_info:
            logger.warning("Empty artist_info for %s – skipping upsert.", artist_name)
            return

        doc = Document(
            page_content=str(artist_info),
            metadata={"artist_name": artist_name},
        )
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = splitter.split_documents([doc])
        self.vector_store.add_documents(chunks, namespace=artist_name)
        logger.info(
            "Stored %d chunks for '%s' in Pinecone.", len(chunks), artist_name
        )

    def query_artist_info(self, artist_name: str, query: str, k: int = 5) -> str:
        """Return concatenated top-k relevant chunks for a free-text query."""
        try:
            results = self.vector_store.similarity_search(
                query, k=k, namespace=artist_name
            )
            logger.info(
                "Pinecone query for '%s': %d results.", artist_name, len(results)
            )
            return "\n".join(r.page_content for r in results)
        except Exception:
            logger.exception("Error querying Pinecone for '%s'.", artist_name)
            return ""
