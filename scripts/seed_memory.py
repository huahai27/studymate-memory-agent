import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import DATA_DIR, DEFAULT_USER_ID
from memory.memory_extractor import MemoryExtractor
from memory.memory_manager import MemoryManager
from memory.sqlite_store import SQLiteMemoryStore
from memory.vector_store import VectorMemoryStore


class RuleOnlyExtractor(MemoryExtractor):
    def extract(self, message: str) -> dict:
        return self._rule_fallback(message)


def seed_memory(user_id: str = DEFAULT_USER_ID) -> int:
    path = DATA_DIR / "simulated_dialogues.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    manager = MemoryManager(
        sqlite_store=SQLiteMemoryStore(),
        vector_store=VectorMemoryStore(),
        extractor=RuleOnlyExtractor(),
    )
    count = 0
    for item in data:
        role = item.get("role", "user")
        content = item.get("content", "").strip()
        if not content:
            continue
        if role == "user":
            manager.process_user_message(user_id, content)
        else:
            manager.save_assistant_message(user_id, content)
        count += 1
    return count


def main() -> None:
    count = seed_memory()
    print(f"已导入 {count} 条模拟数据。")


if __name__ == "__main__":
    main()
