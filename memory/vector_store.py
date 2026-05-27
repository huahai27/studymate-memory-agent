from pathlib import Path
from typing import Any
from uuid import uuid4

from config import CHROMA_DIR, EMBEDDING_MODEL

import chromadb


class VectorMemoryStore:
    """Persistent Chroma vector memory backed by sentence-transformers embeddings."""

    def __init__(
        self,
        persist_path: str | Path = CHROMA_DIR,
        collection_name: str = "studymate_memories",
        embedding_model: str = EMBEDDING_MODEL,
    ) -> None:
        self.persist_path = Path(persist_path)
        self.persist_path.mkdir(parents=True, exist_ok=True)
        self.embedding_model_name = embedding_model
        self._model: Any | None = None
        self.client = chromadb.PersistentClient(path=str(self.persist_path))
        self.collection = self.client.get_or_create_collection(name=collection_name)

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.embedding_model_name, device="cpu")
        return self._model

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    def add_text(self, user_id: str, text: str, metadata: dict[str, Any] | None = None) -> str:
        metadata = dict(metadata or {})
        metadata["user_id"] = user_id
        doc_id = metadata.get("memory_id")
        chroma_id = f"{user_id}-{doc_id or uuid4().hex}"
        self.collection.add(
            ids=[chroma_id],
            documents=[text],
            metadatas=[metadata],
            embeddings=self._embed([text]),
        )
        return chroma_id

    def search(self, user_id: str, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.has_user_memories(user_id):
            return []
        results = self.collection.query(
            query_embeddings=self._embed([query]),
            n_results=top_k,
            where={"user_id": user_id},
        )
        docs = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]
        items: list[dict[str, Any]] = []
        for idx, doc in enumerate(docs):
            items.append(
                {
                    "id": ids[idx] if idx < len(ids) else "",
                    "content": doc,
                    "metadata": metadatas[idx] if idx < len(metadatas) else {},
                    "distance": distances[idx] if idx < len(distances) else None,
                }
            )
        return items

    def clear(self) -> None:
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(name=self.collection.name)

    def clear_user(self, user_id: str) -> None:
        self.collection.delete(where={"user_id": user_id})

    def has_user_memories(self, user_id: str) -> bool:
        result = self.collection.get(where={"user_id": user_id}, limit=1)
        return bool(result.get("ids"))
