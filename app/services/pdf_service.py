import fitz


# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

def extract_text_from_pdf(
    file_path: str
):

    document = None

    try:

        document = fitz.open(
            file_path
        )

        text_parts = []

        for page in document:

            page_text = page.get_text()

            if page_text:

                text_parts.append(
                    page_text
                )

        text = "\n".join(
            text_parts
        )

        pages = len(
            document
        )

        return {

            "text":
                text,

            "pages":
                pages,

            "characters_extracted":
                len(text)
        }

    finally:

        if document is not None:

            document.close()