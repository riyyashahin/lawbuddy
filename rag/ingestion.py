from pathlib import Path
from PyPDF2 import PdfReader
#from langchain_community.embeddings import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from rag.qa import get_conversation_chain
from rag.retrieval import create_bm25_retriever


DOCUMENTS_DIR = Path("documents")


def load_law_book_data():
    pdf_files = list(DOCUMENTS_DIR.glob("*.pdf"))
    documents = get_pdf_documents(pdf_files)
    
    document_chunks = get_text_chunks(documents)
    vectorstore = get_vectorstore(document_chunks)
    bm25_retriever = create_bm25_retriever(
        document_chunks,
        k=20,
        )
    return get_conversation_chain(
        vectorstore,
        bm25_retriever,
    )

def get_pdf_documents(pdf_files) :
    documents = []
    for pdf_file in pdf_files:
        pdf_reader = PdfReader(str(pdf_file))
        for page_number, page in enumerate(pdf_reader.pages, start=1):
            text = page.extract_text()

            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source":pdf_file.name,
                            "page":page_number,
                        },
                    )
                )
    return documents


def get_text_chunks(documents) :
    text_splitter = RecursiveCharacterTextSplitter(
        separators= [
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
        chunk_size = 1500,
        chunk_overlap = 250,
        length_function = len,
    )
    chunks = text_splitter.split_documents(documents)

    for chunk_id, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = chunk_id
    return chunks

def get_vectorstore(document_chunks) :
    #embeddings = OpenAIEmbeddings()
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(
        documents= document_chunks,
        embedding = embeddings,
    )
    return vectorstore