def memory_hit(required_memory: str, retrieved_text: str) -> bool:
    """Simple helper for optional manual analysis; evaluation does not auto-score."""
    if not required_memory:
        return False
    return required_memory in retrieved_text


def truncate_text(text: str, max_len: int = 500) -> str:
    text = text or ""
    return text if len(text) <= max_len else text[:max_len] + "..."
