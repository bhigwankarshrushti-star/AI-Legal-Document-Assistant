from pathlib import Path
import shutil

from langchain_huggingface import (
    HuggingFaceEmbeddings
)

from langchain_community.vectorstores import FAISS


# ============================================================
# DIRECTORIES
# ============================================================

BASE_DIR = Path(
    __file__
).resolve().parents[2]

VECTOR_STORE_DIR = (
    BASE_DIR
    / "data"
    / "vector_store"
)


# ============================================================
# EMBEDDING MODEL
# ============================================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ============================================================
# CURRENT VECTOR STORE
# ============================================================

_current_vector_store = None


# ============================================================
# CREATE VECTOR STORE
# ============================================================

def create_vector_store(
    documents
):

    global _current_vector_store

    if not documents:

        raise ValueError(
            "No documents were provided."
        )

    _current_vector_store = (
        FAISS.from_documents(
            documents,
            embedding_model
        )
    )

    return _current_vector_store


# ============================================================
# GET VECTOR STORE
# ============================================================

def get_vector_store():

    global _current_vector_store

    if _current_vector_store is not None:

        return _current_vector_store

    return load_vector_store()


# ============================================================
# SAVE VECTOR STORE
# ============================================================

def save_vector_store(
    vector_store
):

    if vector_store is None:

        raise ValueError(
            "Cannot save an empty vector store."
        )

    VECTOR_STORE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    vector_store.save_local(
        str(VECTOR_STORE_DIR)
    )

    global _current_vector_store

    _current_vector_store = vector_store


# ============================================================
# LOAD VECTOR STORE
# ============================================================

def load_vector_store():

    global _current_vector_store

    index_file = (
        VECTOR_STORE_DIR
        / "index.faiss"
    )

    pickle_file = (
        VECTOR_STORE_DIR
        / "index.pkl"
    )

    if (
        not index_file.exists()
        or not pickle_file.exists()
    ):

        return None

    try:

        _current_vector_store = (
            FAISS.load_local(
                str(VECTOR_STORE_DIR),
                embedding_model,
                allow_dangerous_deserialization=True
            )
        )

        return _current_vector_store

    except Exception:

        _current_vector_store = None

        return None


# ============================================================
# CLEAR VECTOR STORE
# ============================================================

def clear_vector_store():

    global _current_vector_store

    _current_vector_store = None

    if VECTOR_STORE_DIR.exists():

        shutil.rmtree(
            VECTOR_STORE_DIR,
            ignore_errors=True
        )