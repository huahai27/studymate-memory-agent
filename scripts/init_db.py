from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from memory.sqlite_store import SQLiteMemoryStore


def main() -> None:
    store = SQLiteMemoryStore()
    print(f"SQLite 数据库已初始化：{store.db_path}")


if __name__ == "__main__":
    main()
