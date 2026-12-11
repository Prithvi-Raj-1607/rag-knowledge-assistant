
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="RAG Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 RAG Knowledge Assistant")

st.write(
    "Upload documents, ask questions, "
    "and get AI-powered answers from your knowledge base."
)

st.divider()

# Backend status
st.subheader("Backend Status")

try:
    response = requests.get(
        f"{API_URL}/health",
        timeout=5,
    )

    if response.status_code == 200:
        st.success("Backend is connected and running.")
    else:
        st.error("Backend is responding with an error.")

except requests.exceptions.RequestException:
    st.error("Cannot connect to FastAPI.")

st.divider()

# Document upload
st.subheader("📄 Upload Documents")

uploaded_file = st.file_uploader(
    "Choose a PDF, TXT, or DOCX file",
    type=["pdf", "txt", "docx"],
)

if uploaded_file is not None:

    if st.button("Upload Document"):

        with st.spinner("Uploading and processing document..."):

            try:
                response = requests.post(
                    f"{API_URL}/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type,
                        )
                    },
                    timeout=300,
                )

                if response.status_code == 200:
                    result = response.json()

                    st.success("Document processed successfully!")

                    st.json(result)

                else:
                    st.error(
                        f"Upload failed: {response.text}"
                    )

            except requests.exceptions.RequestException as error:
                st.error(f"Connection error: {error}")



# Document Library
st.divider()

st.subheader("📚 Document Library")

if st.button("Refresh Documents"):

    try:
        response = requests.get(
            f"{API_URL}/documents",
            timeout=30,
        )

        if response.status_code == 200:
            st.session_state["documents"] = response.json()

        else:
            st.error("Could not fetch documents.")

    except requests.exceptions.RequestException as error:
        st.error(f"Connection error: {error}")


if "documents" in st.session_state:

    documents = st.session_state["documents"]

    st.write(
        f"Total documents: {documents['total_documents']}"
    )

    for document in documents["documents"]:

        with st.container(border=True):

            st.write(f"**{document['filename']}**")

            st.caption(
                f"Chunk: {source.get('chunk_index', 'N/A')} | "
                f"Semantic: {source.get('semantic_score', 0):.4f} | "
                f"Keyword: {source.get('keyword_score', 0):.4f} | "
                f"Hybrid: {source.get('hybrid_score', 0):.4f}"
            )

            if st.button(
                "Delete Document",
                key=f"delete_{document['document_id']}",
            ):

                try:
                    response = requests.delete(
                        f"{API_URL}/documents/{document['document_id']}",
                        timeout=60,
                    )

                    if response.status_code == 200:
                        st.success("Document deleted successfully!")

                        st.session_state["documents"] = requests.get(
                            f"{API_URL}/documents",
                            timeout=30,
                        ).json()

                        st.rerun()

                    else:
                        st.error(
                            f"Deletion failed: {response.text}"
                        )

                except requests.exceptions.RequestException as error:
                    st.error(f"Connection error: {error}")


# AI Chat
st.divider()

st.subheader("💬 Ask Your Documents")

if "conversation_id" not in st.session_state:
    st.session_state["conversation_id"] = None

if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []

# Display previous messages
for message in st.session_state["chat_messages"]:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
question = st.chat_input("Ask a question about your documents...")

if question:

    st.session_state["chat_messages"].append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={
                        "question": question,
                        "top_k": 3,
                        "conversation_id": st.session_state["conversation_id"],
                    },
                    timeout=300,
                )

                if response.status_code == 200:

                    result = response.json()

                    st.session_state["conversation_id"] = (
                        result["conversation_id"]
                    )

                    answer = result["result"]["answer"]

                    st.markdown(answer)
                    sources = result["result"].get("sources", [])

                    if sources:
                        with st.expander("📚 View Answer Sources"):
                            for source in sources:
                                st.write(f"**Document:** {source['file']}")

                            if source.get("page") is not None:
                                st.write(f"**Page:** {source['page']}")

                            st.caption(
                                f"Chunk: {source.get('chunk_index', 'N/A')} | "
                                f"Semantic: {source.get('semantic_score', 0):.4f} | "
                                f"Keyword: {source.get('keyword_score', 0):.4f} | "
                                f"Hybrid: {source.get('hybrid_score', 0):.4f}"
                            )

                            st.divider()

                    st.session_state["chat_messages"].append(
                        {
                            "role": "assistant",
                            "content": answer,
                        }
                    )

                else:
                    st.error(
                        f"Request failed: {response.text}"
                    )

            except requests.exceptions.RequestException as error:
                st.error(f"Connection error: {error}")
