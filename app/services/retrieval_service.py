from app.services.vector_service import get_vector_store

import re
from difflib import SequenceMatcher


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def _normalize_text(text):
    """
    Normalize text so that small formatting differences
    do not make duplicate chunks look different.
    """

    if not text:
        return ""

    text = text.lower()

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    # Remove leading/trailing spaces
    text = text.strip()

    return text


# ============================================================
# CHECK WHETHER TWO CHUNKS ARE DUPLICATES
# ============================================================

def _are_similar(text1, text2, threshold=0.90):
    """
    Returns True when two retrieved chunks are highly similar.
    """

    text1 = _normalize_text(text1)
    text2 = _normalize_text(text2)

    if not text1 or not text2:
        return False

    # Exact duplicate
    if text1 == text2:
        return True

    # Very small chunks should only be removed if exactly equal
    if len(text1) < 80 or len(text2) < 80:
        return False

    similarity = SequenceMatcher(
        None,
        text1,
        text2
    ).ratio()

    return similarity >= threshold


# ============================================================
# REMOVE DUPLICATE DOCUMENTS
# ============================================================

def _remove_duplicate_chunks(documents):
    """
    Remove exact and highly similar chunks.

    The returned objects remain LangChain Document objects,
    so the rest of the application can still access:

        document.page_content
        document.metadata
    """

    unique_documents = []

    for document in documents:

        if document is None:
            continue

        text = getattr(
            document,
            "page_content",
            ""
        )

        if not text or not text.strip():
            continue

        duplicate = False

        for existing_document in unique_documents:

            existing_text = getattr(
                existing_document,
                "page_content",
                ""
            )

            if _are_similar(
                text,
                existing_text
            ):
                duplicate = True
                break

        if not duplicate:

            unique_documents.append(
                document
            )

    return unique_documents


# ============================================================
# RETRIEVE DOCUMENT CHUNKS
# ============================================================

def retrieve_chunks(
    question,
    k=10
):
    """
    Retrieve relevant document chunks from FAISS.

    More chunks are initially retrieved so that after
    duplicate removal we still have enough useful results.
    """

    if not question or not question.strip():
        return []

    vector_store = get_vector_store()

    if vector_store is None:
        return []

    try:

        # ----------------------------------------------------
        # Retrieve more results initially
        # ----------------------------------------------------

        results = vector_store.similarity_search(
            question,
            k=k
        )

        if not results:
            return []

        # ----------------------------------------------------
        # Remove duplicate / highly similar chunks
        # ----------------------------------------------------

        unique_results = _remove_duplicate_chunks(
            results
        )

        # ----------------------------------------------------
        # Return only the useful unique chunks
        # ----------------------------------------------------

        return unique_results

    except Exception as exc:

        raise RuntimeError(
            f"FAISS retrieval failed: {exc}"
        ) from exc