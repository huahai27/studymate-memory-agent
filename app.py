import argparse
import sys

from config import DEFAULT_USER_ID, PROMPTS_DIR
from llm.api_client import LLMClient
from memory.memory_manager import MemoryManager
from scripts.seed_memory import seed_memory


MODE_LABELS = {
    "no": "no_memory",
    "short": "short_memory",
    "long": "long_memory",
}

MODE_NAMES = {
    "no_memory": "无记忆",
    "short_memory": "短期记忆",
    "long_memory": "长期记忆",
}


def configure_console() -> None:
    """Prefer UTF-8 output on Windows terminals when supported."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def build_messages(context: dict, user_query: str) -> list[dict[str, str]]:
    answer_prompt = load_prompt("answer_prompt.txt").format(
        profile_memories=context["profile_memories"],
        retrieved_memories=context["retrieved_memories"],
        short_term_context=context["short_term_context"],
        user_query=user_query,
    )
    return [
        {"role": "system", "content": load_prompt("system_prompt.txt")},
        {"role": "user", "content": answer_prompt},
    ]


def print_help() -> None:
    print(
        """
可用命令：
  /help           查看帮助
  /mode no        切换到无记忆模式
  /mode short     切换到短期记忆模式
  /mode long      切换到长期记忆模式
  /profile        查看当前用户长期画像
  /seed           导入模拟数据
  /clear          清空当前用户数据
  /exit           退出
""".strip()
    )


def show_profile(manager: MemoryManager, user_id: str) -> None:
    memories = manager.sqlite_store.get_active_memories(user_id)
    if not memories:
        print("暂无长期画像。")
        return
    print("当前用户长期画像：")
    for item in memories:
        print(f"- [{item['memory_type']}] {item['content']} (confidence={item['confidence']:.2f})")


def handle_command(command: str, manager: MemoryManager, user_id: str, mode: str) -> tuple[bool, str]:
    parts = command.strip().split()
    name = parts[0].lower()

    if name in {"/exit", "/quit", "exit", "quit"}:
        return True, mode
    if name == "/help":
        print_help()
        return False, mode
    if name == "/profile":
        show_profile(manager, user_id)
        return False, mode
    if name == "/seed":
        print("正在导入模拟数据。首次写入向量记忆时会下载 embedding 模型，可能需要几分钟。")
        count = seed_memory(user_id=user_id)
        print(f"已导入 {count} 条模拟数据。")
        return False, mode
    if name == "/clear":
        manager.clear_user_data(user_id)
        print("已清空当前用户数据。")
        return False, mode
    if name == "/mode":
        if len(parts) != 2 or parts[1] not in MODE_LABELS:
            print("用法：/mode no | /mode short | /mode long")
            return False, mode
        mode = MODE_LABELS[parts[1]]
        print(f"已切换到：{MODE_NAMES[mode]}")
        return False, mode

    print("未知命令。输入 /help 查看帮助。")
    return False, mode


def chat_loop(user_id: str, mode: str) -> None:
    manager = MemoryManager(llm_client=LLMClient())
    llm_client = LLMClient()

    print("StudyMate 本地命令行版")
    print(f"用户：{user_id}")
    print(f"当前模式：{MODE_NAMES[mode]}")
    print("输入 /help 查看命令，输入 /exit 退出。")

    while True:
        try:
            user_input = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        if not user_input:
            continue

        if user_input.startswith("/") or user_input.lower() in {"exit", "quit"}:
            should_exit, mode = handle_command(user_input, manager, user_id, mode)
            if should_exit:
                print("已退出。")
                break
            continue

        manager.process_user_message(user_id, user_input)
        context = manager.build_context(user_id, user_input, mode)

        if context.get("retrieved_items"):
            print("\n[本轮召回记忆]")
            for item in context["retrieved_items"]:
                print(f"- {item['content']}")

        print("\nStudyMate：", end="", flush=True)
        answer = llm_client.chat(build_messages(context, user_input))
        print(answer)
        manager.save_assistant_message(user_id, answer)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="StudyMate 本地命令行聊天程序")
    parser.add_argument("--user-id", default=DEFAULT_USER_ID, help="用户 ID，默认读取 .env 的 DEFAULT_USER_ID")
    parser.add_argument(
        "--mode",
        choices=["no", "short", "long"],
        default="long",
        help="记忆模式：no=无记忆，short=短期记忆，long=长期记忆",
    )
    parser.add_argument("--seed", action="store_true", help="启动前导入模拟数据")
    parser.add_argument("--clear", action="store_true", help="启动前清空当前用户数据")
    return parser.parse_args()


def main() -> None:
    configure_console()
    args = parse_args()
    manager = MemoryManager(llm_client=LLMClient())
    if args.clear:
        manager.clear_user_data(args.user_id)
        print("已清空当前用户数据。")
    if args.seed:
        print("正在导入模拟数据。首次写入向量记忆时会下载 embedding 模型，可能需要几分钟。")
        count = seed_memory(user_id=args.user_id)
        print(f"已导入 {count} 条模拟数据。")
    chat_loop(args.user_id, MODE_LABELS[args.mode])


if __name__ == "__main__":
    main()
