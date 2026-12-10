
import ollama


class LLMGenerator:
    """Generate answers using a local Ollama model."""

    def __init__(self, model_name: str = "llama3.2:3b"):
        self.model_name = model_name

    def generate(
        self,
        question: str,
        context: str,
        conversation_history: list[dict] = None,
    ) -> str:
        """Generate an answer using document context and conversation history."""

        if not question.strip():
            raise ValueError("Question cannot be empty")

        if not context.strip():
            raise ValueError("Context cannot be empty")

        history_text = ""

        if conversation_history:
            history_text = "\n".join(
                f"{message['role'].upper()}: {message['content']}"
                for message in conversation_history[-6:]
            )

        prompt = f"""
You are an AI knowledge assistant.

Answer the user's question using ONLY the information
provided in the document context below.

Use conversation history only to understand follow-up
questions and references to previous messages.
Do not treat conversation history as a factual source.

Rules:
1. Do not use outside knowledge.
2. Do not invent facts.
3. Cite factual statements using source references
   such as [1] or [2].
4. Only use citation numbers provided in the context.
5. If the answer is not present in the documents, clearly say:
   "I could not find this information in the uploaded documents."

CONVERSATION HISTORY:
{history_text if history_text else "No previous conversation."}

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

        response = ollama.chat(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        return response["message"]["content"].strip()


    def rewrite_question(
        self,
        question: str,
        conversation_history: list[dict] = None,
    ) -> str:
        """Rewrite a follow-up question as a standalone question."""

        if not conversation_history:
            return question

        history_text = "\n".join(
            f"{message['role'].upper()}: {message['content']}"
            for message in conversation_history[-6:]
        )

        prompt = f"""
Rewrite the latest user question as a standalone question
using the conversation history when necessary.

Rules:
1. Resolve references such as "it", "that", and "they".
2. Preserve the original meaning and intent.
3. Do not answer the question.
4. Do not introduce new facts or topics.
5. If the question is already clear, return it unchanged.
6. Return only the rewritten question.

CONVERSATION HISTORY:
{history_text}

LATEST QUESTION:
{question}

STANDALONE QUESTION:
"""

        response = ollama.chat(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        rewritten_question = response["message"]["content"].strip()

        return rewritten_question or question
