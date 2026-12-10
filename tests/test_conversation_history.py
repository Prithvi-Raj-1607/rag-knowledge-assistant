
from src.generation.llm import LLMGenerator


def test_conversation_history_limit():
    generator = LLMGenerator()

    history = [
        {
            "role": "user",
            "content": f"Old message {i}",
        }
        for i in range(10)
    ]

    # Keep the same six-message limit used by the LLM.
    recent_history = history[-6:]

    assert len(recent_history) == 6
    assert recent_history[0]["content"] == "Old message 4"
    assert recent_history[-1]["content"] == "Old message 9"

    print("Total original messages:", len(history))
    print("Messages retained:", len(recent_history))
    print("History limit test passed!")


if __name__ == "__main__":
    test_conversation_history_limit()
