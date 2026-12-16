import streamlit as st
import requests


# ============================================================
# CONFIG
# ============================================================

BACKEND_URL = (
    "http://127.0.0.1:8000"
)


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="AI Legal Document Assistant",
    page_icon="📄",
    layout="centered"
)


# ============================================================
# SESSION STATE
# ============================================================

if "chat_history" not in st.session_state:

    st.session_state.chat_history = []


if "pdf_key" not in st.session_state:

    st.session_state.pdf_key = 0


if "question_key" not in st.session_state:

    st.session_state.question_key = 0


if "uploaded_documents" not in st.session_state:

    st.session_state.uploaded_documents = []


# ============================================================
# STYLE
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #FFF0F3;
        color: #222222;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# BACKEND ERROR HELPER
# ============================================================

def get_error_message(
    response
):

    try:

        data = response.json()

        return data.get(
            "detail",
            "Unknown backend error."
        )

    except Exception:

        return (
            response.text
            or
            "Unknown backend error."
        )


# ============================================================
# TITLE
# ============================================================

st.title(
    "AI Legal Document Assistant"
)

st.write(
    "Upload one or more legal PDF documents "
    "and analyze them using AI."
)


# ============================================================
# UPLOAD
# ============================================================

st.subheader(
    "📄 Upload Legal Documents"
)

uploaded_files = st.file_uploader(
    "Choose one or more legal PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    key=(
        f"pdf_uploader_"
        f"{st.session_state.pdf_key}"
    )
)


# ============================================================
# SELECTED FILES
# ============================================================

if uploaded_files:

    st.subheader(
        "Selected Documents"
    )

    for file in uploaded_files:

        st.write(
            f"📄 {file.name}"
        )


# ============================================================
# UPLOAD BUTTON
# ============================================================

if uploaded_files:

    if st.button(
        "Upload PDF(s)",
        type="primary"
    ):

        try:

            files = []

            for uploaded_file in uploaded_files:

                files.append(
                    (
                        "files",
                        (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf"
                        )
                    )
                )

            with st.spinner(
                "Processing PDF documents..."
            ):

                response = requests.post(
                    f"{BACKEND_URL}/upload",
                    files=files,
                    timeout=300
                )

            if response.status_code == 200:

                result = response.json()

                if result.get(
                    "status"
                ) == "success":

                    st.session_state.uploaded_documents = (
                        result.get(
                            "uploaded_documents",
                            []
                        )
                    )

                    st.success(
                        result.get(
                            "message",
                            "Documents uploaded successfully."
                        )
                    )

                    # ----------------------------------------
                    # Document details
                    # ----------------------------------------

                    documents = result.get(
                        "documents",
                        []
                    )

                    if documents:

                        st.write(
                            "### 📚 Document Information"
                        )

                        for item in documents:

                            if isinstance(
                                item,
                                dict
                            ):

                                filename = item.get(
                                    "filename",
                                    "Unknown"
                                )

                                pages = item.get(
                                    "pages",
                                    0
                                )

                                chunks = item.get(
                                    "total_chunks",
                                    0
                                )

                                st.write(
                                    f"📄 **{filename}**"
                                )

                                st.write(
                                    f"Pages: {pages}"
                                )

                                st.write(
                                    f"Chunks: {chunks}"
                                )

                    st.write(
                        f"📑 Total pages: "
                        f"{result.get('total_pages', 0)}"
                    )

                    st.write(
                        f"🔤 Total characters: "
                        f"{result.get('total_characters', 0)}"
                    )

                    st.write(
                        f"🧩 Total chunks: "
                        f"{result.get('total_chunks', 0)}"
                    )

            else:

                st.error(
                    f"Upload failed "
                    f"(HTTP {response.status_code})"
                )

                st.warning(
                    get_error_message(
                        response
                    )
                )

        except requests.exceptions.ConnectionError:

            st.error(
                "Could not connect to FastAPI backend."
            )

        except requests.exceptions.Timeout:

            st.error(
                "Upload request timed out."
            )

        except Exception as exc:

            st.error(
                f"Unexpected upload error: {exc}"
            )


# ============================================================
# CURRENT DOCUMENTS
# ============================================================

if st.session_state.uploaded_documents:

    st.subheader(
        "📚 Current Documents"
    )

    for filename in (
        st.session_state.uploaded_documents
    ):

        st.write(
            f"📄 {filename}"
        )


# ============================================================
# ASK QUESTION
# ============================================================

st.subheader(
    "❓ Ask a Question"
)

question = st.text_input(
    "Enter your question:",
    key=(
        f"question_input_"
        f"{st.session_state.question_key}"
    )
)


if st.button(
    "Ask Question",
    type="primary"
):

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

    elif not st.session_state.uploaded_documents:

        st.warning(
            "Please upload at least one PDF first."
        )

    else:

        try:

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                response = requests.get(
                    f"{BACKEND_URL}/search",
                    params={
                        "question": question
                    },
                    timeout=180
                )

            if response.status_code == 200:

                result = response.json()

                answer = result.get(
                    "answer",
                    "No answer returned."
                )

                sources = result.get(
                    "sources",
                    []
                )

                st.session_state.chat_history.append(
                    {
                        "question":
                            result.get(
                                "question",
                                question
                            ),

                        "answer":
                            answer,

                        "sources":
                            sources
                    }
                )

                st.success(
                    "Answer generated!"
                )

                st.write(
                    "### 🤖 Answer"
                )

                st.write(
                    answer
                )

                if sources:

                    st.write(
                        "### 📚 Sources"
                    )

                    for index, source in enumerate(
                        sources,
                        start=1
                    ):

                        st.write(
                            f"**Source {index}**"
                        )

                        if isinstance(
                            source,
                            dict
                        ):

                            source_name = source.get(
                                "source",
                                "Unknown document"
                            )

                            source_text = source.get(
                                "text",
                                ""
                            )

                            st.write(
                                f"📄 {source_name}"
                            )

                            st.write(
                                source_text
                            )

                        else:

                            st.write(
                                str(source)
                            )

            else:

                st.error(
                    f"Question request failed "
                    f"(HTTP {response.status_code})"
                )

                st.warning(
                    get_error_message(
                        response
                    )
                )

        except requests.exceptions.ConnectionError:

            st.error(
                "Could not connect to FastAPI backend."
            )

        except requests.exceptions.Timeout:

            st.error(
                "Question request timed out."
            )

        except Exception as exc:

            st.error(
                f"Unexpected question error: {exc}"
            )


# ============================================================
# CHAT HISTORY
# ============================================================

if st.session_state.chat_history:

    st.subheader(
        "💬 Chat History"
    )

    for chat in (
        st.session_state.chat_history
    ):

        st.write(
            "### ❓ Question"
        )

        st.write(
            chat.get(
                "question",
                ""
            )
        )

        st.write(
            "### 🤖 Answer"
        )

        st.write(
            chat.get(
                "answer",
                ""
            )
        )

        sources = chat.get(
            "sources",
            []
        )

        if sources:

            st.write(
                "### 📚 Sources"
            )

            for index, source in enumerate(
                sources,
                start=1
            ):

                st.write(
                    f"**Source {index}**"
                )

                if isinstance(
                    source,
                    dict
                ):

                    st.write(
                        f"📄 "
                        f"{source.get('source', 'Unknown')}"
                    )

                    st.write(
                        source.get(
                            "text",
                            ""
                        )
                    )

                else:

                    st.write(
                        str(source)
                    )

        st.divider()


# ============================================================
# CLEAR CHAT
# ============================================================

if st.button(
    "Clear Chat"
):

    st.session_state.chat_history = []

    st.success(
        "Chat history cleared."
    )


# ============================================================
# SUMMARY
# ============================================================

st.subheader(
    "📝 Generate Summary"
)

if st.button(
    "Generate Summary"
):

    if not st.session_state.uploaded_documents:

        st.warning(
            "Please upload at least one PDF first."
        )

    else:

        try:

            with st.spinner(
                "Generating document summary..."
            ):

                response = requests.get(
                    f"{BACKEND_URL}/summary",
                    timeout=240
                )

            if response.status_code == 200:

                result = response.json()

                st.success(
                    "Summary generated!"
                )

                st.write(
                    result.get(
                        "summary",
                        "No summary returned."
                    )
                )

            else:

                st.error(
                    f"Summary failed "
                    f"(HTTP {response.status_code})"
                )

                st.warning(
                    get_error_message(
                        response
                    )
                )

        except requests.exceptions.ConnectionError:

            st.error(
                "Could not connect to FastAPI backend."
            )

        except requests.exceptions.Timeout:

            st.error(
                "Summary request timed out."
            )

        except Exception as exc:

            st.error(
                f"Summary error: {exc}"
            )


# ============================================================
# KEY INFORMATION
# ============================================================

st.subheader(
    "📋 Extract Key Information"
)

if st.button(
    "Extract Key Information"
):

    if not st.session_state.uploaded_documents:

        st.warning(
            "Please upload at least one PDF first."
        )

    else:

        try:

            with st.spinner(
                "Extracting key information..."
            ):

                response = requests.get(
                    f"{BACKEND_URL}/extract-info",
                    timeout=240
                )

            if response.status_code == 200:

                result = response.json()

                st.success(
                    "Key information extracted!"
                )

                st.write(
                    result.get(
                        "key_information",
                        "No information returned."
                    )
                )

            else:

                st.error(
                    "Key information extraction failed "
                    f"(HTTP {response.status_code})"
                )

                st.warning(
                    get_error_message(
                        response
                    )
                )

        except requests.exceptions.ConnectionError:

            st.error(
                "Could not connect to FastAPI backend."
            )

        except requests.exceptions.Timeout:

            st.error(
                "Key information request timed out."
            )

        except Exception as exc:

            st.error(
                f"Key information error: {exc}"
            )


# ============================================================
# RESET DOCUMENTS
# ============================================================

st.subheader(
    "🔄 Reset Documents"
)

if st.button(
    "Reset Documents"
):

    try:

        response = requests.post(
            f"{BACKEND_URL}/reset",
            timeout=60
        )

        if response.status_code == 200:

            st.session_state.chat_history = []

            st.session_state.uploaded_documents = []

            st.session_state.pdf_key += 1

            st.session_state.question_key += 1

            st.success(
                "All documents and chat history "
                "have been cleared."
            )

            st.rerun()

        else:

            st.error(
                f"Reset failed "
                f"(HTTP {response.status_code})"
            )

            st.warning(
                get_error_message(
                    response
                )
            )

    except requests.exceptions.ConnectionError:

        st.error(
            "Could not connect to FastAPI backend."
        )

    except Exception as exc:

        st.error(
            f"Reset error: {exc}"
        )