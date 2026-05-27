import csv
import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import DATA_DIR, OUTPUTS_DIR, PROMPTS_DIR, DEFAULT_USER_ID
from llm.api_client import LLMClient
from memory.memory_manager import MemoryManager


MODES = ["no_memory", "short_memory", "long_memory"]


def run_eval(user_id: str = DEFAULT_USER_ID) -> Path:
    manager = MemoryManager()
    llm_client = LLMClient()
    questions = json.loads((DATA_DIR / "test_questions.json").read_text(encoding="utf-8"))
    answer_template = (PROMPTS_DIR / "answer_prompt.txt").read_text(encoding="utf-8")
    system_prompt = (PROMPTS_DIR / "system_prompt.txt").read_text(encoding="utf-8")
    output_path = OUTPUTS_DIR / "eval_results.csv"

    rows = []
    for question in questions:
        for mode in MODES:
            query = question["question"]
            context = manager.build_context(user_id, query, mode)
            prompt = answer_template.format(
                profile_memories=context["profile_memories"],
                retrieved_memories=context["retrieved_memories"],
                short_term_context=context["short_term_context"],
                user_query=query,
            )
            answer = llm_client.chat(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ]
            )
            rows.append(
                {
                    "id": question["id"],
                    "mode": mode,
                    "question": query,
                    "required_memory": question["required_memory"],
                    "expected_behavior": question["expected_behavior"],
                    "retrieved_memories": context["retrieved_memories"],
                    "answer": answer,
                }
            )

    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def main() -> None:
    output_path = run_eval()
    print(f"评测结果已保存：{output_path}")


if __name__ == "__main__":
    main()
