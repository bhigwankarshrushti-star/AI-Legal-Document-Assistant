from pathlib import Path
from typing import List
import shutil

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from langchain_core.documents import Document

from app.services.pdf_service import extract_text_from_pdf
from app.services.text_splitter import split_text

from app.services.vector_service import (
    create_vector_store,
    save_vector_store,
    get_vector_store,
    clear_vector_store
)

from app.services.retrieval_service import retrieve_chunks

from app.services.gemini_service import (
    generate_answer,
    summarize_document,
    extract_key_information,
    GeminiError,
    GeminiQuotaExceededError,
    GeminiPermissionDeniedError,
    GeminiModelNotFoundError,
    GeminiGenerationError
)


# ============================================================
# APPLICATION
# ============================================================

app = FastAPI(
    title="AI Legal Document Assistant",
    description="AI-powered legal document analysis using RAG",
    version="4.0.0"
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ============================================================
# DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = (
    BASE_DIR
    / "data"
    / "uploads"
)

VECTOR_STORE_DIR = (
    BASE_DIR
    / "data"
    / "vector_store"
)

UPLOAD_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# ACTIVE DOCUMENT STATE
# ============================================================

uploaded_files: List[str] = []
chunks: List[Document] = []


# ============================================================
# HOME
# ============================================================

@app.get("/")
def home():

    return {
        "status": "success",
        "message": "AI Legal Document Assistant is running."
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "Healthy",
        "service": "AI Legal Document Assistant",
        "documents_loaded": len(uploaded_files),
        "chunks_loaded": len(chunks)
    }


# ============================================================
# PREPARE DOCUMENTS
# ============================================================

def prepare_documents(
    raw_chunks,
    filename
):

    documents = []

    for index, chunk in enumerate(
        raw_chunks,
        start=1
    ):

        if isinstance(
            chunk,
            Document
        ):

            document = chunk

            if document.metadata is None:
                document.metadata = {}

            document.metadata["source"] = filename
            document.metadata["chunk_id"] = index

        else:

            document = Document(
                page_content=str(chunk),
                metadata={
                    "source": filename,
                    "chunk_id": index
                }
            )

        documents.append(document)

    return documents


# ============================================================
# CREATE UNIQUE FILENAME
# ============================================================

def get_safe_filename(filename):

    filename = Path(
        filename or ""
    ).name

    if not filename:
        raise ValueError(
            "File does not have a valid filename."
        )

    if not filename.lower().endswith(".pdf"):
        raise ValueError(
            f"Only PDF files are allowed: {filename}"
        )

    return filename


# ============================================================
# UPLOAD MULTIPLE PDFS
# ============================================================

@app.post("/upload")
async def upload_pdf(
    files: List[UploadFile] = File(...)
):

    global uploaded_files
    global chunks

    if not files:

        raise HTTPException(
            status_code=400,
            detail="Please upload at least one PDF file."
        )

    # --------------------------------------------------------
    # Validate all files first
    # --------------------------------------------------------

    validated_files = []

    for file in files:

        try:

            filename = get_safe_filename(
                file.filename
            )

            validated_files.append(
                (file, filename)
            )

        except ValueError as exc:

            raise HTTPException(
                status_code=400,
                detail=str(exc)
            )

    # --------------------------------------------------------
    # Temporary state
    # --------------------------------------------------------

    new_uploaded_files = []
    new_chunks = []
    file_details = []

    # --------------------------------------------------------
    # Process every PDF
    # --------------------------------------------------------

    for file, filename in validated_files:

        file_path = (
            UPLOAD_DIR
            / filename
        )

        try:

            # Save PDF
            with open(
                file_path,
                "wb"
            ) as buffer:

                shutil.copyfileobj(
                    file.file,
                    buffer
                )

            # Extract text
            result = extract_text_from_pdf(
                str(file_path)
            )

            extracted_text = result.get(
                "text",
                ""
            )

            if not extracted_text.strip():

                raise ValueError(
                    f"No readable text found in {filename}."
                )

            # Split
            raw_chunks = split_text(
                extracted_text
            )

            # Convert to LangChain Documents
            documents = prepare_documents(
                raw_chunks,
                filename
            )

            if not documents:

                raise ValueError(
                    f"Could not create chunks for {filename}."
                )

            new_uploaded_files.append(
                filename
            )

            new_chunks.extend(
                documents
            )

            file_details.append(
                {
                    "filename": filename,
                    "pages": result.get(
                        "pages",
                        0
                    ),
                    "characters_extracted": result.get(
                        "characters_extracted",
                        len(extracted_text)
                    ),
                    "total_chunks": len(documents)
                }
            )

        except Exception as exc:

            raise HTTPException(
                status_code=500,
                detail=(
                    f"Could not process "
                    f"{filename}: {exc}"
                )
            )

    # --------------------------------------------------------
    # Check chunks
    # --------------------------------------------------------

    if not new_chunks:

        raise HTTPException(
            status_code=400,
            detail="No document chunks were created."
        )

    # --------------------------------------------------------
    # Create ONE combined FAISS store
    # --------------------------------------------------------

    try:

        vector_store = create_vector_store(
            new_chunks
        )

        save_vector_store(
            vector_store
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=(
                "Could not create FAISS vector store: "
                f"{exc}"
            )
        )

    # --------------------------------------------------------
    # Update active state ONLY after success
    # --------------------------------------------------------

    uploaded_files = new_uploaded_files
    chunks = new_chunks

    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    return {

        "status": "success",

        "message": (
            f"{len(uploaded_files)} "
            "PDF document(s) uploaded "
            "and processed successfully."
        ),

        "documents": file_details,

        "uploaded_documents":
            uploaded_files,

        "total_files":
            len(uploaded_files),

        "total_pages":
            sum(
                item["pages"]
                for item in file_details
            ),

        "total_characters":
            sum(
                item["characters_extracted"]
                for item in file_details
            ),

        "total_chunks":
            len(chunks)
    }


# ============================================================
# BUILD COMPLETE DOCUMENT CONTEXT
# ============================================================

def build_document_context(
    max_chars=100000
):

    if not chunks:
        return ""

    parts = []
    total_chars = 0

    for document in chunks:

        metadata = (
            document.metadata
            or {}
        )

        source = metadata.get(
            "source",
            "Unknown document"
        )

        content = (
            document.page_content
            or ""
        )

        block = (
            f"\n[DOCUMENT: {source}]\n"
            f"{content}\n"
        )

        remaining = (
            max_chars
            - total_chars
        )

        if remaining <= 0:
            break

        if len(block) <= remaining:

            parts.append(block)

            total_chars += len(block)

        else:

            parts.append(
                block[:remaining]
            )

            break

    return "\n".join(parts)


# ============================================================
# ASK QUESTION
# ============================================================

@app.get("/search")
def search(
    question: str
):

    if not question or not question.strip():

        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    if not uploaded_files or not chunks:

        raise HTTPException(
            status_code=400,
            detail="Please upload at least one PDF first."
        )

    # --------------------------------------------------------
    # Retrieval
    # --------------------------------------------------------

    try:

        results = retrieve_chunks(
            question,
            k=6
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=(
                f"Document retrieval failed: {exc}"
            )
        )

    # --------------------------------------------------------
    # No result
    # --------------------------------------------------------

    if not results:

        return {

            "status": "success",

            "documents":
                uploaded_files,

            "question":
                question,

            "answer":
                (
                    "I couldn't find this information "
                    "in the uploaded document."
                ),

            "sources": []
        }

    # --------------------------------------------------------
    # Build retrieved context
    # --------------------------------------------------------

    context_parts = []
    sources = []

    for document in results:

        metadata = (
            document.metadata
            or {}
        )

        source = metadata.get(
            "source",
            "Unknown document"
        )

        content = (
            document.page_content
            or ""
        )

        context_parts.append(
            f"[DOCUMENT: {source}]\n"
            f"{content}"
        )

        sources.append(
            {
                "source": source,
                "text": content
            }
        )

    context = "\n\n".join(
        context_parts
    )

    # --------------------------------------------------------
    # Gemini + local fallback
    # --------------------------------------------------------

    try:

        answer = generate_answer(
            context,
            question
        )

    except Exception as exc:

        answer = (
            "Unable to generate an AI answer. "
            "Relevant document information:\n\n"
            + context[:3000]
        )

    return {

        "status": "success",

        "documents":
            uploaded_files,

        "question":
            question,

        "answer":
            answer,

        "sources":
            sources
    }


# ============================================================
# SUMMARY
# ============================================================

@app.get("/summary")
def summary():

    if not uploaded_files or not chunks:

        raise HTTPException(
            status_code=400,
            detail="Please upload at least one PDF first."
        )

    context = build_document_context(
        max_chars=100000
    )

    try:

        result = summarize_document(
            context
        )

    except Exception:

        result = (
            "Summary could not be generated."
        )

    return {

        "status": "success",

        "summary":
            result
    }


# ============================================================
# EXTRACT KEY INFORMATION
# ============================================================

@app.get("/extract-info")
def extract_info():

    if not uploaded_files or not chunks:

        raise HTTPException(
            status_code=400,
            detail="Please upload at least one PDF first."
        )

    context = build_document_context(
        max_chars=100000
    )

    try:

        result = extract_key_information(
            context
        )

    except Exception:

        result = (
            "Key information could not be extracted."
        )

    return {

        "status": "success",

        "key_information":
            result
    }


# ============================================================
# RESET
# ============================================================

@app.post("/reset")
def reset():

    global uploaded_files
    global chunks

    uploaded_files = []
    chunks = []

    # Clear FAISS
    try:

        clear_vector_store()

    except Exception:
        pass

    # Delete PDFs
    if UPLOAD_DIR.exists():

        for item in UPLOAD_DIR.iterdir():

            try:

                if item.is_file():

                    item.unlink()

                elif item.is_dir():

                    shutil.rmtree(
                        item,
                        ignore_errors=True
                    )

            except Exception:
                pass

    return {

        "status": "success",

        "message": (
            "All documents, vector data "
            "and document state have been cleared."
        )
    }


# ============================================================
# GEMINI ERROR HANDLER
# ============================================================

@app.exception_handler(
    GeminiError
)
async def gemini_error_handler(
    request,
    exc
):

    if isinstance(
        exc,
        GeminiQuotaExceededError
    ):

        return JSONResponse(
            status_code=503,
            content={
                "detail":
                    "Gemini quota/rate limit exceeded. "
                    "The application should use its "
                    "document-based fallback."
            }
        )

    if isinstance(
        exc,
        GeminiPermissionDeniedError
    ):

        return JSONResponse(
            status_code=403,
            content={
                "detail":
                    "Gemini API access was denied. "
                    "Please check your API key."
            }
        )

    if isinstance(
        exc,
        GeminiModelNotFoundError
    ):

        return JSONResponse(
            status_code=502,
            content={
                "detail":
                    str(exc)
            }
        )

    return JSONResponse(
        status_code=502,
        content={
            "detail":
                str(exc)
        }
    )