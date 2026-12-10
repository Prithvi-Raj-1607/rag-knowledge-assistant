from src.database.connection import get_connection


class ConversationRepository:
    """Manage conversation history in PostgreSQL."""

    def create_conversation(self, conversation_id: str):
        """Create a conversation if it does not already exist."""

        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO conversations (id)
                    VALUES (%s)
                    ON CONFLICT (id) DO NOTHING;
                    """,
                    (conversation_id,),
                )

    def save_messages(
        self,
        conversation_id: str,
        messages: list[dict],
    ):
        """Save multiple messages to a conversation."""

        if not messages:
            return

        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO messages (
                        conversation_id,
                        role,
                        content
                    )
                    VALUES (%s, %s, %s);
                    """,
                    [
                        (
                            conversation_id,
                            message["role"],
                            message["content"],
                        )
                        for message in messages
                    ],
                )

    def get_history(self, conversation_id: str):
        """Retrieve all messages from a conversation."""

        with get_connection() as connection:
            with connection.cursor() as cursor:

                cursor.execute(
                    """
                    SELECT role, content
                    FROM messages
                    WHERE conversation_id = %s
                    ORDER BY id ASC;
                    """,
                    (conversation_id,),
                )

                return [
                    {
                        "role": row[0],
                        "content": row[1],
                    }
                    for row in cursor.fetchall()
                ]

    def conversation_exists(self, conversation_id: str) -> bool:
        """Check whether a conversation exists."""

        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1
                        FROM conversations
                        WHERE id = %s
                    );
                    """,
                    (conversation_id,),
                )

                return cursor.fetchone()[0]
