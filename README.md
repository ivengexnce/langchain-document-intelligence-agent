# LangChain Document Intelligence Agent

[![Python 3.11](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python)](https://python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker)](https://docker.com/)
[![LangChain](https://img.shields.io/badge/LangChain-RAG%20Agent-1C3C3C?style=flat)](https://langchain.com/)
[![Security Verified](https://img.shields.io/badge/Security-Prompt%20Injection%20Hardened-green)](file:///)
[![Deployment: Docker](https://img.shields.io/badge/Deploy-Render%20Docker-46E3B7?logo=render)](https://render.com/)

> **Enterprise Retrieval-Augmented Generation (RAG) agent featuring dynamic text chunking, vector similarity thresholding, Tavily web search fallback, and strict XML prompt injection delimiters.**

---

## 🎯 Target Role Alignment & Positioning

- **Primary Target:** **AI Engineering Intern** / **GenAI Software Engineer**
- **Recommender Score:** **Flagship Role Champion (10/10)**
- **Why This Project Hires:** Demonstrates mastery of production GenAI architectures: vector database ingestion, hierarchical retrieval thresholding, autonomous agent tool fallback, containerization, and defense against prompt injection attacks (OWASP LLM01).

---

## 🏗️ System Architecture & Data Flow

```mermaid
flowchart TD
    A[Document Upload / User Query] --> B{Is File Upload?}
    B -->|Yes| C[File Validation: Check Extension & Size <= 10MB]
    C --> D[Recursive Chunking: 512 Tokens, 50 Overlap]
    D --> E[Vector Storage & Token Indexing]
    
    B -->|No| F[Search Vector Chunks with Cosine Threshold >= 0.30]
    F --> G{Threshold Met?}
    G -->|Yes: Chunks Found| H[Assemble Context from Top-K Chunks]
    G -->|No: Below Threshold| I[Agent Fallback: Tavily Live Web Search Tool]
    I --> J[Assemble Web Evidence Context]
    
    H --> K[Wrap in XML Delimiters: <retrieved_context>]
    J --> K
    K --> L[Gemini 1.5 Flash Inference with Anti-Injection System Prompt]
    L --> M[Structured Response: Answer + Citations + Method Used]
```

---

## ⚡ Computational Complexity & Performance Deep-Dive

| Operation | Time Complexity | Space Complexity | Description |
| :--- | :---: | :---: | :--- |
| **Recursive Text Chunking** | $\mathcal{O}(N)$ | $\mathcal{O}(N)$ | Linear single-pass sliding window splitting ($chunk\_size=512$, $overlap=50$) |
| **Vector Similarity Search** | $\mathcal{O}(C 	imes d)$ | $\mathcal{O}(C 	imes d)$ | Compares query vector against $C$ indexed document chunks of dimension $d$ |
| **Tavily Fallback Tool** | $\mathcal{O}(1)$ network | $\mathcal{O}(1)$ | Triggered only when internal chunk similarity falls below threshold |
| **Conversation Memory** | $\mathcal{O}(1)$ | $\mathcal{O}(K)$ | Bounded FIFO queue maintaining exactly the last $K=5$ turns |

---

## 🔑 ATS Keywords & Technical Stack Matrix

- **Languages:** Python 3.11+, Dockerfile.
- **RAG & GenAI Frameworks:** LangChain, Retrieval-Augmented Generation (RAG), Recursive Text Chunking, Vector Embeddings, Cosine Similarity Filtering.
- **Agentic Capabilities:** Tavily Web Search Tool, Fallback Heuristics, Multi-Turn Sliding Memory, Source Citation Extraction.
- **Backend & APIs:** FastAPI, Pydantic, Uvicorn, Asynchronous File I/O, RESTful API.
- **DevOps & Containerization:** Docker, Docker Compose, Multi-Stage Builds, Render Container Service.

---

## 🛡️ Pre-Flight Security Audit (`/security` Verified)

- **OWASP LLM01 Prompt Injection Mitigation:** All retrieved document content is wrapped inside explicit `<retrieved_context>` XML tags. The system prompt instructs the LLM to treat tag contents strictly as passive data and ignore embedded directives.
- **File Upload Protection:** Enforces strict whitelist validation (`.txt`, `.pdf`, `.md`, `.json`, `.csv`, `.docx`) and rejects payloads exceeding 10MB to protect against denial-of-service.
- **Secret Isolation:** API keys loaded strictly from `.env`; dummy `.env.example` provided.

---

## 🎤 Verbatim Interview Pitch & Defense

> *"I engineered a production-grade Document Intelligence Agent using FastAPI and LangChain. When users upload documents, the engine performs recursive character chunking with a 50-token overlap. Queries are searched against chunk vectors; if the similarity score is below our 0.30 threshold, the agent autonomously falls back to a live Tavily web search tool to prevent hallucinations. To defend against indirect prompt injection (OWASP LLM01), retrieved chunks are isolated within strict XML boundary tags with explicit system directives preventing command execution within context."*

---

## 🚀 Turnkey Cloud Deployment (Docker / Render)

### 1. Run with Docker Compose:
```bash
docker-compose up --build
```
Open `http://localhost:8000` to interact with the API and UI.

### 2. Deploy to Render (`render.yaml`):
- Connect repository to **Render**.
- Select **Web Service** with **Docker** environment.
- Render automatically builds `Dockerfile` and binds port `8000`.
- Add `GEMINI_API_KEY` and `TAVILY_API_KEY` in Render environment variables.
