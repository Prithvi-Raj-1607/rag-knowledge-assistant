
from src.generation.llm import LLMGenerator

# Initialize the LLM generator
generator = LLMGenerator()

# Sample document context
context = """
Supervised Learning uses labelled training data.
Unsupervised Learning discovers hidden patterns in data.
Machine Learning is a branch of Artificial Intelligence.
"""

# Ask a question
question = "What is supervised learning?"

# Generate an answer
answer = generator.generate(
    question=question,
    context=context,
)

print("Question:", question)
print("\nDocument Context:")
print(context)

print("\nGenerated Answer:")
print(answer)

# Validate response
assert isinstance(answer, str)
assert len(answer) > 0

print("\nAll LLM tests passed!")
