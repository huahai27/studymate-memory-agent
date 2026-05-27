from pathlib import Path
import shutil
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import CHROMA_DIR, DB_PATH


def main() -> None:
    if DB_PATH.exists():
        DB_PATH.unlink()
        print(f"已删除：{DB_PATH}")
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
        print(f"已删除：{CHROMA_DIR}")
    print("数据已重置。")


if __name__ == "__main__":
    main()
