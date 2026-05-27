from typing import Any

from llm.api_client import LLMClient
from .memory_extractor import MemoryExtractor
from .sqlite_store import SQLiteMemoryStore
from .vector_store import VectorMemoryStore


class MemoryManager:
    """Coordinates short-term dialogue history and long-term profile/vector memory."""

    def __init__(
        self,
        sqlite_store: SQLiteMemoryStore | None = None,
        vector_store: VectorMemoryStore | None = None,
        extractor: MemoryExtractor | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.sqlite_store = sqlite_store or SQLiteMemoryStore()
        self.vector_store = vector_store or VectorMemoryStore()
        self.extractor = extractor or MemoryExtractor(llm_client=llm_client)

    def process_user_message(self, user_id: str, message: str) -> dict[str, Any]:
        self.sqlite_store.add_dialogue(user_id, "user", message)
        memory = self.extractor.extract(message)
        if memory.get("should_write_memory"):
            memory_id = self.sqlite_store.add_memory(
                user_id=user_id,
                memory_type=memory["memory_type"],
                content=memory["content"],
                confidence=memory.get("confidence", 1.0),
            )
            self.vector_store.add_text(
                user_id=user_id,
                text=memory["content"],
                metadata={
                    "memory_id": memory_id,
                    "memory_type": memory["memory_type"],
                    "confidence": memory.get("confidence", 1.0),
                },
            )
            memory["memory_id"] = memory_id
        return memory

    def save_assistant_message(self, user_id: str, content: str) -> int:
        return self.sqlite_store.add_dialogue(user_id, "assistant", content)

    def build_context(self, user_id: str, query: str, mode: str) -> dict[str, Any]:
        if mode == "no_memory":
            return {
                "short_term_context": "",
                "profile_memories": "",
                "retrieved_memories": "",
                "profile_items": [],
                "retrieved_items": [],
            }

        recent = self.sqlite_store.get_recent_dialogues(user_id, limit=12)
        short_text = "\n".join(f"{item['role']}: {item['content']}" for item in recent[-12:])
        if mode == "short_memory":
            return {
                "short_term_context": short_text,
                "profile_memories": "",
                "retrieved_memories": "",
                "profile_items": [],
                "retrieved_items": [],
            }

        profile_items = self.sqlite_store.get_active_memories(user_id)
        retrieved_items = self.vector_store.search(user_id, query, top_k=5)
        profile_text = "\n".join(
            f"- [{item['memory_type']}] {item['content']} (confidence={item['confidence']:.2f})"
            for item in profile_items
        )
        retrieved_text = "\n".join(f"- {item['content']}" for item in retrieved_items)
        return {
            "short_term_context": short_text,
            "profile_memories": profile_text,
            "retrieved_memories": retrieved_text,
            "profile_items": profile_items,
            "retrieved_items": retrieved_items,
        }

    def clear_user_data(self, user_id: str) -> None:
        self.sqlite_store.clear_user_data(user_id)
        self.vector_store.clear_user(user_id)
