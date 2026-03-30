# ingest.py
# Run this ONCE to process the PDF and build the Chroma vector database.
# After running, chroma_db/ folder will be created with all embeddings saved.

import os
import fitz                          # PyMuPDF — reads PDF files
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────
PDF_PATH    = "From_Unconciousness_to_Consciousness.pdf"
CHROMA_DIR  = "./chroma_db"
COLLECTION  = "from_unconsciousness_to_consciousness"
CHUNK_SIZE  = 800
CHUNK_OVERLAP = 100

def load_pdf(path: str) -> list[Document]:
    """
    Extract text from every page of the PDF.
    Each page becomes one Document with page number in metadata.
    """
    print(f"\n📖 Loading PDF: {path}")

    if not os.path.exists(path):
        raise FileNotFoundError(f"PDF not found at: {path}")

    pdf  = fitz.open(path)
    docs = []

    for page_num in range(len(pdf)):
        page = pdf[page_num]
        text = page.get_text().strip()

        # Skip empty pages
        if not text:
            continue

        docs.append(Document(
            page_content=text,
            metadata={
                "source":      PDF_PATH,
                "page":        page_num + 1,      # 1-indexed for humans
                "total_pages": len(pdf)
            }
        ))

    pdf.close()
    print(f"✅ Loaded {len(docs)} pages with text")
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    """
    Split pages into smaller chunks.
    Smaller chunks = more precise retrieval.
    """
    print(f"\n✂️  Splitting {len(docs)} pages into chunks...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "]  # try paragraph → line → sentence → word
    )

    chunks = splitter.split_documents(docs)

    print(f"✅ Created {len(chunks)} chunks")
    print(f"   Chunk size:    {CHUNK_SIZE} chars")
    print(f"   Chunk overlap: {CHUNK_OVERLAP} chars")
    print(f"   Avg per page:  {len(chunks) // len(docs)} chunks/page")
    return chunks


def build_vector_db(chunks: list[Document]) -> Chroma:
    """
    Embed all chunks and store in Chroma vector database.
    Saved to chroma_db/ folder — persists between runs.
    """
    print(f"\n🔢 Embedding {len(chunks)} chunks with OpenAI...")
    print(f"   This may take 1-2 minutes depending on book size...")

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Delete existing DB if it exists — fresh build
    if os.path.exists(CHROMA_DIR):
        print(f"   Removing existing DB at {CHROMA_DIR}...")
        import shutil
        shutil.rmtree(CHROMA_DIR)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION
    )

    count = vectorstore._collection.count()
    print(f"✅ Vector DB created at {CHROMA_DIR}")
    print(f"   Collection: {COLLECTION}")
    print(f"   Total chunks stored: {count}")
    return vectorstore


def verify_db(vectorstore: Chroma):
    """
    Quick sanity check — search for a test query
    to confirm the DB is working correctly.
    """
    print(f"\n🔍 Verifying vector DB with test search...")

    test_query = "What is consciousness?"
    results    = vectorstore.similarity_search(test_query, k=2)

    print(f"   Test query: '{test_query}'")
    print(f"   Results found: {len(results)}")

    for i, doc in enumerate(results):
        page = doc.metadata.get("page", "?")
        snippet = doc.page_content[:120].replace("\n", " ")
        print(f"\n   Result {i+1} (Page {page}):")
        print(f"   {snippet}...")


def main():
    print("=" * 55)
    print("  From Unconsciousness to Consciousness")
    print("  Vector DB Ingestion Pipeline")
    print("=" * 55)

    # Step 1 — Load PDF
    docs = load_pdf(PDF_PATH)

    # Step 2 — Split into chunks
    chunks = split_documents(docs)

    # Step 3 — Build vector DB
    vectorstore = build_vector_db(chunks)

    # Step 4 — Verify it works
    verify_db(vectorstore)

    print("\n" + "=" * 55)
    print("✅ Ingestion complete!")
    print(f"   Run main.py to start the API server")
    print("=" * 55)


if __name__ == "__main__":
    main()