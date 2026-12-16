from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text(text):

    if not text:
        return []

    text = str(text).strip()

    if not text:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    return splitter.split_text(text)