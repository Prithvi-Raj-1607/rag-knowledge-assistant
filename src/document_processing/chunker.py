def split_into_sentences(text: str) -> list[str]:
    """Split text into individual sentences."""

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text.strip(),
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]
import re

def chunk_text(
    documents: list[dict],
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[dict]:
    """Split documents into sentence-aware overlapping chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    chunks = []

    for document in documents:
        text = document["text"]
        metadata = document["metadata"]

        sentences = split_into_sentences(text)

        current_sentences = []
        current_length = 0
        chunk_index = 0

        for sentence in sentences:

            # Check whether adding this sentence exceeds chunk size
            if (
                current_sentences
                and current_length + len(sentence) + 1 > chunk_size
            ):
                # Save the current chunk
                chunk = " ".join(current_sentences)

                chunks.append({
                    "text": chunk,
                    "metadata": {
                        **metadata,
                        "chunk_index": chunk_index,
                    },
                })

                chunk_index += 1

                # Preserve overlapping sentences
                overlap_sentences = []
                overlap_length = 0

                for previous_sentence in reversed(current_sentences):
                    sentence_length = len(previous_sentence) + 1

                    if overlap_length + sentence_length > overlap:
                        break

                    overlap_sentences.insert(0, previous_sentence)
                    overlap_length += sentence_length

                current_sentences = overlap_sentences
                current_length = overlap_length

            # Add the new sentence
            current_sentences.append(sentence)
            current_length += len(sentence) + 1

        # Save the remaining sentences
        if current_sentences:
            chunk = " ".join(current_sentences)

            chunks.append({
                "text": chunk,
                "metadata": {
                    **metadata,
                    "chunk_index": chunk_index,
                },
            })

    return chunks
