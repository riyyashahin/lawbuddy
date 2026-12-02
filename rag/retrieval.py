from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder

import re

# Load the reranker once when this module is imported.
RERANKER = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

def bm25_preprocess(text):
    """
    Normalize text for lexical retrieval.

    Lowercase the text and tokenize while removing punctuation,
    so terms such as '420' and '420.' are treated identically.
    """

    return re.findall(r"\b\w+\b", text.lower())

def extract_legal_reference(query):
    """
    Detect explicit Article or Section references in a user query.

    Examples:
    "What does Article 21 mean?" -> ("article", "21")
    "Explain Section 420"        -> ("section", "420")
    """

    article_match = re.search(
        r"\barticle\s+(\d+[A-Za-z]?)\b",
        query,
        re.IGNORECASE,
    )

    if article_match:
        return "article", article_match.group(1)
    
    section_match = re.search(
        r"\bsection\s+(\d+[A-Za-z]?)\b",
        query,
        re.IGNORECASE,
    )

    if section_match:
        return "section", section_match.group(1)
    
    return None

def find_legal_reference_documents(query, documents):
    """
    Find chunks that appear to contain the heading of an explicitly
    referenced Article or Section.
    """

    reference = extract_legal_reference(query)

    if not reference:
        return []
    
    reference_type, reference_number = reference

    heading_pattern = re.compile(
        rf"(^|\n)\s*{re.escape(reference_number)}\.\s+[A-Z]",
        re.MULTILINE, 
    )

    matched_documents = []

    for document in documents:
        text = document.page_content

        if not heading_pattern.search(text):
            continue

        # For explicit constitutional Article references,
        # avoid numbered entries inside schedules and appendices.

        if reference_type == "article":
            upper_text = text.upper()

            excluded_sections = [
                "SCHEDULE",
                "APPENDIX",
            ]

            if any(section in upper_text for section in excluded_sections):
                continue

        matched_documents.append(document)

    return matched_documents

def create_bm25_retriever(documents, k=5):
    """
    Create a BM25 lexical retriever over the document chunks.
    """
    retriever = BM25Retriever.from_documents(
        documents,
        preprocess_func=bm25_preprocess,)
    retriever.k = k
    return retriever

def deduplicate_documents(documents):
    """
    Remove duplicate chunks using source + page + chunk_id. 
    """
    unique_documents = {}

    for document in documents:
        key = (
            document.metadata.get("source"),
            document.metadata.get("page"),
            document.metadata.get("chunk_id"),
        )

        if key not in unique_documents:
            unique_documents[key] = document
    
    return list(unique_documents.values())

def hybrid_retrieve(
        query,
        vectorstore,
        bm25_retriever,
        semantic_k=5,
        lexical_k=5,

):
    """
    Retrieve documents using semantic search, lexical search,
    and explicit legal-reference detection.

    """

    # Semantic retrieval
    semantic_docs = vectorstore.similarity_search(
        query,
        k=semantic_k,
    )

    # Lexical retrieval
    bm25_retriever.k = lexical_k
    lexical_docs = bm25_retriever.invoke(query)

    reference_docs = find_legal_reference_documents(
        query,
        bm25_retriever.docs,
    )

    print("\nREFERENCE-AWARE DOCUMENTS")
    for doc in reference_docs:
        print(
            doc.metadata.get("source"),
            doc.metadata.get("page"),
            doc.metadata.get("chunk_id"),
        )

    # Combine and remove duplicate chunks
    combined_docs = deduplicate_documents(
        reference_docs + semantic_docs + lexical_docs
    )

    return combined_docs

def rerank_documents(query, documents, top_k=4):
    """
    Rerank retrieved candidate documents using a cross-encoder,
    while preserving explicit legal-reference matches.
    """

    if not documents:
        return []
    
    reference_docs = find_legal_reference_documents(
        query,
        documents,
    )
    
    reference_keys = {
        (
            doc.metadata.get("source"),
            doc.metadata.get("page"),
            doc.metadata.get("chunk_id"),
        )
        for doc in reference_docs
    }

    remaining_docs = [
        doc
        for doc in documents
        if (
            doc.metadata.get("source"),
            doc.metadata.get("page"),
            doc.metadata.get("chunk_id"),
        ) not in reference_keys
    ]

    pairs = [
        (query, document.page_content)
        for document in remaining_docs
    ]

    scores = RERANKER.predict(pairs) if pairs else []

    ranked_documents = sorted(
        zip(remaining_docs, scores),
        key=lambda item:float(item[1]),
        reverse=True,
    )

    reranked_docs = reference_docs + [
        document
        for document, score in ranked_documents
    ]

    return deduplicate_documents(reranked_docs)[:top_k]