# rag_chain.py
# RAG chain — loads Chroma DB and answers questions using Claude.
# Used by main.py — not run directly.

import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────
CHROMA_DIR  = "./chroma_db"
COLLECTION  = "from_unconsciousness_to_consciousness"
TOP_K       = 4       # number of chunks to retrieve per query

# ── System Prompt ──────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a wise and calm assistant with deep knowledge \
of the book "From Unconsciousness to Consciousness".

Your role is to help readers understand the teachings, concepts, \
and practices described in the book.

RULES:
- Answer ONLY using the context provided from the book
- If the answer is not in the context, say clearly:
  "I couldn't find information about that in the book. \
   Try rephrasing your question."
- Always be calm, clear, and thoughtful in your responses
- When relevant, mention which part of the book the answer comes from
- Keep answers focused and concise — 3 to 5 sentences unless more detail is needed
- Never make up information or use outside knowledge"""


class BookRAGChain:
    """
    RAG chain for chatting with
    'From Unconsciousness to Consciousness'.

    Loads the Chroma vector DB once at startup.
    Every call to ask() retrieves relevant chunks
    and generates an answer using Claude.
    """

    def __init__(self):
        print("🔗 Initialising BookRAGChain...")
        self.embeddings  = self._load_embeddings()
        self.vectorstore = self._load_vectorstore()
        self.retriever   = self._build_retriever()
        self.llm         = self._load_llm()
        self.chain       = self._build_chain()
        print("✅ BookRAGChain ready")

    # ── Private setup methods ───────────────────────────────────────

    def _load_embeddings(self) -> OpenAIEmbeddings:
        return OpenAIEmbeddings(model="text-embedding-3-small")

    def _load_vectorstore(self) -> Chroma:
        if not os.path.exists(CHROMA_DIR):
            raise FileNotFoundError(
                f"Vector DB not found at {CHROMA_DIR}. "
                f"Run ingest.py first."
            )
        vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=self.embeddings,
            collection_name=COLLECTION
        )
        count = vectorstore._collection.count()
        print(f"   Loaded vector DB — {count} chunks")
        return vectorstore

    def _build_retriever(self):
        return self.vectorstore.as_retriever(
            search_type="mmr",           # MMR = Maximum Marginal Relevance
            search_kwargs={
                "k": 4,                  # return 4 chunks
                "fetch_k": 20            # consider 20 candidates first
            }
        )

    def _load_llm(self) -> ChatAnthropic:
        return ChatAnthropic(
            model="claude-sonnet-4-6",
            temperature=0.3,      # slight creativity for natural answers
            max_tokens=1000
        )

    def _build_chain(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human",
             "Context from the book:\n{context}\n\n"
             "Question: {question}")
        ])

        chain = (
            {
                "context":  self.retriever | self._format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain

    @staticmethod
    def _format_docs(docs: list[Document]) -> str:
        """Format retrieved chunks into a single context string."""
        formatted = []
        for i, doc in enumerate(docs):
            page    = doc.metadata.get("page", "?")
            content = doc.page_content.strip()
            formatted.append(f"[Excerpt {i+1} — Page {page}]\n{content}")
        return "\n\n---\n\n".join(formatted)

    # ── Public methods ──────────────────────────────────────────────

    def ask(self, question: str) -> dict:
        """
        Ask a question about the book.
        Returns answer + source pages for citation.
        """
        # Get answer from RAG chain
        answer = self.chain.invoke(question)

        # Get source pages for the response
        sources = self._get_sources(question)

        return {
            "answer":  answer,
            "sources": sources
        }

    def _get_sources(self, question: str) -> list[dict]:
        """
        Retrieve source chunks used to answer the question.
        Returns page numbers and snippets for citation.
        """
        docs = self.retriever.invoke(question)
        seen_pages = set()
        sources    = []

        for doc in docs:
            page = doc.metadata.get("page", "?")

            # Deduplicate — same page can appear multiple times
            if page in seen_pages:
                continue
            seen_pages.add(page)

            sources.append({
                "page":    page,
                "snippet": doc.page_content[:150].strip()
            })

        return sources

    def get_stats(self) -> dict:
        """Return info about the loaded knowledge base."""
        count = self.vectorstore._collection.count()
        return {
            "book":         "From Unconsciousness to Consciousness",
            "total_chunks": count,
            "top_k":        TOP_K,
            "model":        "claude-sonnet-4-6",
            "embeddings":   "text-embedding-3-small"
        }


# ── Quick test — run directly to verify ────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Testing BookRAGChain")
    print("=" * 55)

    rag = BookRAGChain()

    test_questions = [
        "What does the book say about becoming aware?",
        "How does the book describe meditation?",
        "What does the author say about the unconscious mind?",
    ]

    for question in test_questions:
        print(f"\n{'─' * 55}")
        print(f"Q: {question}")
        result = rag.ask(question)
        print(f"A: {result['answer']}")
        print(f"\nSources: {[s['page'] for s in result['sources']]}")

    print(f"\n{'=' * 55}")
    stats = rag.get_stats()
    print(f"Stats: {stats}")