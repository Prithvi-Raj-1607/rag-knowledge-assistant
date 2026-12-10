
from src.generation.llm import LLMGenerator


def test_query_rewriting():
    generator = LLMGenerator()

    history = [
        {
            "role": "user",
            "content": "What is supervised learning?",
        },
        {
            "role": "assistant",
            "content": (
                "Supervised learning uses labelled "
                "training data."
            ),
        },
    ]

    question = "Can you explain it in simpler words?"

    rewritten_question = generator.rewrite_question(
        question=question,
        conversation_history=history,
    )

    print("\nOriginal question:")
    print(question)

    print("\nRewritten question:")
    print(rewritten_question)

    assert rewritten_question.strip()
    assert "supervised learning" in rewritten_question.lower()

    print("\nQuery rewriting test passed!")


if __name__ == "__main__":
    test_query_rewriting()
