from google import genai
from google.genai import types, errors

from app.config import GEMINI_API_KEY

import re


# ============================================================
# GEMINI CLIENT
# ============================================================

client = None

if GEMINI_API_KEY:

    try:

        client = genai.Client(
            api_key=GEMINI_API_KEY
        )

    except Exception:

        client = None


# ============================================================
# MODELS
# ============================================================

ANSWER_MODELS = [
    "gemini-3.5-flash",
    "gemini-2.5-flash"
]

ANALYSIS_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite"
]


# ============================================================
# CUSTOM EXCEPTIONS
# ============================================================

class GeminiError(Exception):
    pass


class GeminiQuotaExceededError(
    GeminiError
):
    pass


class GeminiPermissionDeniedError(
    GeminiError
):
    pass


class GeminiModelNotFoundError(
    GeminiError
):
    pass


class GeminiGenerationError(
    GeminiError
):
    pass


# ============================================================
# API ERROR CONVERTER
# ============================================================

def _convert_api_error(
    exc,
    model
):

    code = getattr(
        exc,
        "code",
        None
    )

    message = str(exc)

    upper_message = message.upper()

    # --------------------------------------------------------
    # QUOTA
    # --------------------------------------------------------

    if (
        code == 429
        or "RESOURCE_EXHAUSTED" in upper_message
        or "QUOTA" in upper_message
        or "RATE LIMIT" in upper_message
    ):

        return GeminiQuotaExceededError(
            f"Gemini quota/rate limit exceeded "
            f"for {model}."
        )

    # --------------------------------------------------------
    # PERMISSION
    # --------------------------------------------------------

    if (
        code in (401, 403)
        or "PERMISSION DENIED" in upper_message
        or "UNAUTHORIZED" in upper_message
        or "API KEY" in upper_message
    ):

        return GeminiPermissionDeniedError(
            "Gemini API access was denied. "
            "Please check your API key and project access."
        )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    if (
        code == 404
        or "NOT_FOUND" in upper_message
        or (
            "MODEL" in upper_message
            and "NOT FOUND" in upper_message
        )
    ):

        return GeminiModelNotFoundError(
            f"Gemini model '{model}' was not found."
        )

    # --------------------------------------------------------
    # SERVER
    # --------------------------------------------------------

    if code in (
        500,
        502,
        503,
        504
    ):

        return GeminiGenerationError(
            "Gemini service is temporarily unavailable."
        )

    return GeminiGenerationError(
        f"Gemini API error: {message}"
    )


# ============================================================
# GEMINI GENERATION
# ============================================================

def _generate(
    prompt,
    models,
    max_output_tokens=800
):

    if not prompt or not prompt.strip():

        raise GeminiGenerationError(
            "Gemini prompt is empty."
        )

    if client is None:

        raise GeminiGenerationError(
            "Gemini client is unavailable."
        )

    last_error = None

    for model in models:

        try:

            response = client.models.generate_content(

                model=model,

                contents=prompt,

                config=types.GenerateContentConfig(
                    max_output_tokens=max_output_tokens
                )
            )

            text = getattr(
                response,
                "text",
                None
            )

            if text and text.strip():

                return text.strip()

            last_error = GeminiGenerationError(
                "Gemini returned an empty response."
            )

        except errors.APIError as exc:

            last_error = _convert_api_error(
                exc,
                model
            )

            continue

        except Exception as exc:

            last_error = GeminiGenerationError(
                f"Gemini generation failed: {exc}"
            )

            continue

    raise (
        last_error
        or GeminiGenerationError(
            "Gemini generation failed."
        )
    )


# ============================================================
# TEXT PROCESSING HELPERS
# ============================================================

def _words(text):

    return set(
        re.findall(
            r"[a-zA-Z0-9]+",
            text.lower()
        )
    )


def _sentences(text):

    if not text:
        return []

    cleaned = text.replace(
        "\n",
        " "
    )

    sentences = re.split(
        r"(?<=[.!?])\s+",
        cleaned
    )

    return [
        s.strip()
        for s in sentences
        if len(s.strip()) > 20
    ]


# ============================================================
# LOCAL QUESTION FALLBACK
# ============================================================

def _fallback_answer(
    context,
    question
):

    question_words = _words(
        question
    )

    sentences = _sentences(
        context
    )

    scored = []

    for sentence in sentences:

        sentence_words = _words(
            sentence
        )

        overlap = len(
            question_words
            &
            sentence_words
        )

        if overlap > 0:

            scored.append(
                (
                    overlap,
                    sentence
                )
            )

    scored.sort(
        key=lambda item: item[0],
        reverse=True
    )

    if not scored:

        return (
            "I couldn't find this information "
            "in the uploaded document."
        )

    best_sentences = [
        sentence
        for _, sentence
        in scored[:3]
    ]

    return (
        " ".join(
            best_sentences
        )
    )[:2500]


# ============================================================
# LOCAL SUMMARY FALLBACK
# ============================================================

def _fallback_summary(
    context
):

    parts = re.split(
        r"\[DOCUMENT:\s*([^\]]+)\]",
        context
    )

    if len(parts) < 3:

        sentences = _sentences(
            context
        )

        return (
            "\n".join(
                sentences[:10]
            )
            or
            "No readable document content was found."
        )

    output = []

    for index in range(
        1,
        len(parts),
        2
    ):

        filename = parts[
            index
        ].strip()

        body = ""

        if index + 1 < len(parts):

            body = parts[
                index + 1
            ]

        sentences = _sentences(
            body
        )

        if sentences:

            summary = " ".join(
                sentences[:6]
            )

        else:

            summary = (
                "No readable text found."
            )

        output.append(
            f"### {filename}\n"
            f"{summary}"
        )

    return "\n\n".join(
        output
    )


# ============================================================
# LOCAL KEY INFORMATION FALLBACK
# ============================================================

def _find_field(
    context,
    keywords
):

    sentences = _sentences(
        context
    )

    for sentence in sentences:

        lower = sentence.lower()

        for keyword in keywords:

            if keyword in lower:

                return sentence

    return "Not mentioned"


def _fallback_key_information(
    context
):

    fields = {

        "Employee Name": [
            "employee name",
            "employee:"
        ],

        "Company Name": [
            "company name",
            "employer",
            "company:"
        ],

        "Job Title": [
            "job title",
            "designation",
            "position"
        ],

        "Salary": [
            "salary",
            "compensation",
            "annual ctc",
            "monthly salary"
        ],

        "Joining Date": [
            "joining date",
            "start date",
            "commencement"
        ],

        "Working Hours": [
            "working hours",
            "work hours",
            "office hours"
        ],

        "Work Location": [
            "work location",
            "office location",
            "place of work"
        ],

        "Probation Period": [
            "probation"
        ],

        "Notice Period": [
            "notice period"
        ],

        "Leave Policy": [
            "leave policy",
            "annual leave",
            "paid leave"
        ],

        "Remote Work Policy": [
            "remote work",
            "work from home",
            "hybrid"
        ],

        "Termination Conditions": [
            "termination",
            "terminate"
        ],

        "Confidentiality Period": [
            "confidentiality",
            "confidential",
            "nda"
        ]
    }

    result = []

    for field, keywords in fields.items():

        value = _find_field(
            context,
            keywords
        )

        result.append(
            f"{field}: {value}"
        )

    return "\n".join(
        result
    )


# ============================================================
# QUESTION ANSWERING
# ============================================================

def generate_answer(
    context,
    question
):

    prompt = f"""
You are an AI Legal Document Assistant.

Use ONLY the provided document context.

Rules:

1. Do not use outside knowledge.
2. Do not invent facts.
3. Do not assume information.
4. If the answer is not present, say:
"I couldn't find this information in the uploaded document."
5. Mention the document name when useful.
6. Answer clearly and briefly.

DOCUMENT CONTEXT:

{context}

QUESTION:

{question}
"""

    try:

        return _generate(
            prompt,
            ANSWER_MODELS,
            500
        )

    except GeminiError:

        # Local fallback
        return _fallback_answer(
            context,
            question
        )


# ============================================================
# SUMMARY
# ============================================================

def summarize_document(
    context
):

    prompt = f"""
You are an AI Legal Document Assistant.

Summarize the uploaded legal documents.

Use ONLY the provided text.

Keep EACH document separate.

For each document include:

- Document name
- Purpose
- Important parties
- Important dates
- Financial terms
- Employee obligations
- Company obligations
- Notice conditions
- Termination conditions
- Important policies

If something is unavailable:
Not mentioned

Do not invent information.

DOCUMENTS:

{context}
"""

    try:

        return _generate(
            prompt,
            ANALYSIS_MODELS,
            1200
        )

    except GeminiError:

        return _fallback_summary(
            context
        )


# ============================================================
# KEY INFORMATION
# ============================================================

def extract_key_information(
    context
):

    prompt = f"""
You are an AI Legal Document Assistant.

Analyze ONLY the uploaded legal documents.

Keep each document separate.

Extract:

1. Employee Name
2. Company Name
3. Job Title
4. Salary
5. Joining Date
6. Working Hours
7. Work Location
8. Probation Period
9. Notice Period
10. Leave Policy
11. Remote Work Policy
12. Termination Conditions
13. Confidentiality Period

If information is not available:

Not mentioned

Do not invent information.

DOCUMENTS:

{context}
"""

    try:

        return _generate(
            prompt,
            ANALYSIS_MODELS,
            1500
        )

    except GeminiError:

        return _fallback_key_information(
            context
        )