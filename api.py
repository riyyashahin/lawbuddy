from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
from pydantic import BaseModel
from langchain_classic.memory import ConversationBufferMemory

from rag.ingestion import load_law_book_data

DOCUMENTS_DIR = Path("documents")
DOCUMENTS_DIR.mkdir(exist_ok=True)
MAX_FILE_SIZE = 20 * 1024 * 1024 # 20 MB

app = FastAPI(
    title="LawBuddy API",
    description="RAG-based Indian Law Question Answering API",
    version="1.0.0"
)

# Load the RAG pipeline once when the application starts
conversation = load_law_book_data()

# Phase 1: in-memory session store
session_memories = {}

class ChatRequest(BaseModel):
    session_id: str
    question: str

@app.get("/health")
def health_check():
    return {"status" : "healthy"}

@app.post("/chat")
def chat(request: ChatRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    if request.session_id not in session_memories:
        session_memories[request.session_id] = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
        )

    memory = session_memories[request.session_id]

    answer = conversation(
        request.question,
        memory,
        )

    return {
        "answer": answer
    }

@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    global conversation

    #1. Basic file-type validation
    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )
    
    #2. Create a safe destination path
    filename = Path(file.filename).name
    file_path = DOCUMENTS_DIR / filename

    # Prevent accidental overwrite
    if file_path.exists():
        raise HTTPException(
            status_code=409,
            detail="A document with this filename already exists."
        )

    #3. Read and save uploaded file
    contents = await file.read()

    #4. Reject oversized files
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="PDF must be 20MB or smaller."
        )
    
    #5. Basic PDF-content validation
    if not contents.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid PDF."
        )
    
    #6. Save only after validation phases
    with open(file_path, "wb") as output_file:
        output_file.write(contents)

    #7. Rebuild the RAG pipeline 
    try:
        new_conversation = load_law_book_data()
    except Exception:
        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Document could not be processed."
        )
    
    #8. Replace the active pipeline only after rebuild succeeds

    conversation = new_conversation 

    return {
        "message": "Document uploaded and indexed successfully.",
        "filename": filename,
    }
