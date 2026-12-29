import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from app.services.rag_engine import SimpleRAGEngine

app = FastAPI(title="LangChain Document Intelligence Agent")

_allowed_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials="*" not in _allowed_origins,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response

rag_engine = SimpleRAGEngine()
conversation_memory = [] # Last 5 turns

class ChatRequest(BaseModel):
    message: str
    document_id: str | None = None
    top_k: int = 4

@app.get("/", response_class=HTMLResponse)
def home():
    template_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
    if os.path.exists(template_path):
        with open(template_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>Document Intelligence Agent Running</h1>"

ALLOWED_EXTENSIONS = {'.txt', '.md', '.json', '.csv', '.pdf', '.doc', '.docx'}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB limit (OWASP DoS Protection)

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'. Allowed: {list(ALLOWED_EXTENSIONS)}")

    try:
        content_bytes = await file.read()
        if len(content_bytes) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(status_code=413, detail="File size exceeds maximum allowed 10MB limit")
        text = content_bytes.decode("utf-8", errors="ignore")
        metadata = rag_engine.ingest_text(file.filename, text)
        return {
            "status": "success",
            "document_id": metadata["id"],
            "filename": metadata["filename"],
            "chunks_created": metadata["chunk_count"],
            "ingest_time_ms": metadata["ingest_time_ms"]
        }
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to process uploaded document.")

@app.post("/chat")
def chat(req: ChatRequest):
    query = req.message.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # Step 1: Query hybrid BM25 + TF-IDF cosine chunks
    chunks = rag_engine.search_chunks(
        query, top_k=max(1, min(8, req.top_k)), threshold=0.25, document_id=req.document_id
    )
    method_used = "rag"
    citations = []

    if chunks:
        context_text = "\n---\n".join([f"[{c['filename']} @ {c['char_range']}]: {c['text']}" for c in chunks])
        citations = [f"{c['filename']} (hybrid: {c['score']}, cosine: {c['cosine']})" for c in chunks]
    else:
        # Fallback to Tavily Web Search
        method_used = "web_search"
        web_results = rag_engine.search_tavily(query)
        context_text = "\n---\n".join([f"[{w.get('title', 'Web')}]: {w.get('content', '')}" for w in web_results])
        citations = [w.get("url", "https://tavily.com") for w in web_results]

    # Step 2: Query LLM with bounded conversation history
    answer = rag_engine.query_gemini(query, context_text, history=conversation_memory)

    # Step 3: Maintain 5-turn memory
    conversation_memory.append({"user": query, "assistant": answer, "method": method_used})
    if len(conversation_memory) > 5:
        conversation_memory.pop(0)

    return {
        "answer": answer,
        "method_used": method_used,
        "citations": citations,
        "context_snippet": context_text[:300]
    }

@app.get("/documents")
def get_documents():
    return list(rag_engine.documents.values())

@app.delete("/document/{doc_id}")
def delete_document(doc_id: str):
    if doc_id in rag_engine.documents:
        del rag_engine.documents[doc_id]
        rag_engine.chunks = [c for c in rag_engine.chunks if c["doc_id"] != doc_id]
        return {"status": "deleted", "doc_id": doc_id}
    raise HTTPException(status_code=404, detail="Document not found")

@app.get("/debug")
def debug():
    return {
        "memory_turns_retained": len(conversation_memory),
        "memory_history": conversation_memory,
        "total_documents": len(rag_engine.documents),
        "total_chunks_indexed": len(rag_engine.chunks)
    }

@app.get("/health")
def health():
    return {"status": "healthy"}
