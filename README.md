# 🔥 Heat Treatment Furnace Predictive Maintenance — Multimodal RAG System

**Student:** GHANSHYAM &nbsp;|&nbsp; **ID:** 2024TM05062  
**Course:** Multimodal Retrieval-Augmented Generation Bootcamp — BITS Pilani WILP  
**Assignment:** End-to-End Multimodal RAG System with FastAPI

---

## Problem Statement

### Domain Identification

I work as a Maintenance In-Charge at a Heat Treatment Process Plant that operates continuous-mesh-belt and sealed-quench batch furnaces for **carburizing** of gears, shafts, crown wheels, and pinions used in automotive gearboxes and rear axles. The plant runs 24×7 and is designed for uninterrupted production. Every hour of unplanned downtime translates to lost production, wasted energy (the furnaces consume significant natural gas to maintain 950 °C), and costly scrapping of in-process components.

### Problem Description

Inside a carburizing furnace operating at 950 °C, several rotating equipment items are critical: **circulation fans** (atmosphere stirring), **quench oil pumps**, **conveyor drive motors**, and **carbon-potential control blower motors**. These components are not easily accessible during operation due to the extreme temperature and the reactive endothermic atmosphere (CO + H₂). Failure of any one of these directly stops the entire line.

The maintenance team accumulates a large body of knowledge in the form of **multimodal technical documents**: vibration analysis reports (containing FFT spectrum images and severity tables), OEM maintenance manuals (with component diagrams and tolerance tables), ISO 10816 / ISO 20816 vibration severity standard charts, heat treatment process logs (temperature profiles as graphs), and root-cause analysis reports (text + failure photos + data tables).

Traditional document search fails us because:
- **Severity tables** embedded in PDFs cannot be queried with keyword search (e.g., "what is the ISO alarm threshold for a 3 kW fan at 1500 RPM?")
- **FFT spectrum images** contain critical fault signatures (ball-pass frequency, bearing defect frequency) that are invisible to text search
- Knowledge is spread across dozens of PDFs in different formats — OEM manuals, ISO standards, and internal RCA reports

### Why This Problem Is Unique

This is not a generic document Q&A problem. The challenges specific to our domain include:

1. **Multimodal fault signatures**: A bearing defect shows up as a peak in an FFT spectrum image AND in a vibration alarm table AND in a written RCA report. A correct diagnosis requires cross-modal retrieval.
2. **Specialised terminology**: Terms like "1× running speed harmonics", "BPFO (Ball Pass Frequency Outer race)", "case depth HRC 58–62", and "endothermic atmosphere carbon potential 0.8%" require domain-tuned prompting to interpret correctly.
3. **Temperature-dependent thresholds**: ISO 10816 severity zones differ between bearing housings at ambient temperature and those at 950 °C operating conditions — standard search tools cannot reason about this context.
4. **Tabular alarm thresholds**: Maintenance decisions ("stop the machine" vs "monitor closely") are driven by values in structured tables that plain text search cannot reliably retrieve.

### Why RAG Is the Right Approach

Fine-tuning a model on our maintenance PDFs is impractical: our document corpus updates continuously (new RCA reports, new OEM service bulletins), fine-tuning is expensive, and a fine-tuned model cannot cite its sources. Manual search is slow and error-prone under production pressure.

RAG solves this because:
- **Grounded answers**: The LLM can only draw on retrieved chunks — it cannot hallucinate a vibration threshold that was never in our documents
- **Source citations**: Every answer includes filename, page, and chunk type — the maintenance engineer can verify the primary source before acting
- **Corpus extensibility**: Adding a new OEM manual requires only a `POST /ingest` call — no retraining
- **Multimodal retrieval**: Image summaries of FFT spectra are embedded alongside text and tables — a query about a spectrum anomaly will retrieve both the image description and the relevant tabular severity data

### Expected Outcomes

A successful system enables a maintenance engineer to:
- Ask *"What is the ISO 10816 Zone D alarm velocity for the quench pump motor?"* and receive a table-grounded answer with the exact source row cited
- Ask *"Describe the bearing defect pattern visible in the FFT chart from the March 2024 analysis report"* and receive an image-summary-grounded answer
- Ask *"What corrective action was recommended when the circulation fan showed 12 mm/s RMS vibration?"* and receive a cross-modal answer combining text from the RCA report and values from the alarm table
- Support shift engineers in making rapid, documented, evidence-based maintenance decisions without needing to search through dozens of PDFs manually

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    INGESTION PIPELINE                           │
│                                                                 │
│  PDF Upload  →  Docling Parser  →  Text Chunks                 │
│  (POST /ingest)      │           →  Table Chunks  →  Embedder  │
│                      │           →  Image Chunks               │
│                      └──────────→  VLM (Gemini)  ──┘           │
│                                   Image Summaries  →  ChromaDB │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                     QUERY PIPELINE                              │
│                                                                 │
│  Question  →  Embedder  →  ChromaDB Query  →  Top-K Chunks    │
│  (POST /query)   │                                   │         │
│                  │         Domain Prompt  ←───────────┘         │
│                  └──────→  Gemini 1.5 Flash LLM                │
│                              │                                  │
│                              ↓                                  │
│                     Grounded Answer + Source References         │
└─────────────────────────────────────────────────────────────────┘
```

### Component Flow

```
FastAPI (main.py)
    │
    ├── POST /ingest
    │       └── IngestionPipeline
    │               ├── PDFParser (Docling → PyMuPDF fallback)
    │               ├── VisionModel (Gemini 1.5 Flash VLM)
    │               ├── Embedder (sentence-transformers/all-MiniLM-L6-v2)
    │               └── VectorStore (ChromaDB PersistentClient)
    │
    ├── POST /query
    │       └── RAGChain
    │               ├── Embedder (query embedding)
    │               ├── VectorStore.query() with metadata filter
    │               └── LLMModel (Gemini 1.5 Flash)
    │
    ├── GET  /health   → VectorStore.get_stats()
    ├── GET  /documents → VectorStore.list_documents()
    └── DELETE /documents/{filename} → VectorStore.delete_document()
```

---

## Technology Choices

| Component | Choice | Justification |
|---|---|---|
| **PDF Parser** | Docling (PyMuPDF fallback) | Docling produces structured table objects (not raw text), accurately extracts embedded images with bounding boxes, and handles scanned PDFs via OCR. PyMuPDF is the fallback for environments where Docling's heavy dependencies cannot be installed. |
| **Embedding Model** | `all-MiniLM-L6-v2` | Runs locally — no API key required for embeddings. 384-dim vectors are fast to index and query. Semantic performance is strong for technical English. For production, can swap to OpenAI or Cohere without changing the interface. |
| **Vector Store** | ChromaDB (persistent) | Chosen over FAISS because ChromaDB's `where` clause allows metadata filtering by `chunk_type` (text/table/image) without post-processing. Persistent mode means the index survives server restarts. Document-level deletion is native. |
| **LLM** | Gemini 1.5 Flash | 1M-token context window handles large retrieved chunks. Instruction following is excellent for technical Q&A. Same API key as the VLM (single credential). Free tier is adequate for assignment workloads. |
| **VLM (Vision)** | Gemini 1.5 Flash | Natively multimodal — same model handles both image summarisation and text generation. Excellent at reading engineering charts, FFT spectra, and labeled diagrams. No additional credential needed. |
| **Framework** | FastAPI | Native Pydantic integration for automatic schema validation and Swagger docs. Async support. Better suited to production APIs than Gradio/Streamlit (which are UI tools, not API servers). |

---

## Setup Instructions

### Prerequisites
- Python 3.10 or 3.11
- A Google Gemini API key (free at https://aistudio.google.com/app/apikey)

### 1. Clone the Repository

```bash
git clone https://github.com/ghanshyam2024/heat-treatment-rag.git
cd heat-treatment-rag
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** The first run downloads the `all-MiniLM-L6-v2` model (~90 MB) into a local cache. This is a one-time download.

### 4. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and set your Gemini API key:

```
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

### 5. Start the Server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API is now available at `http://localhost:8000`  
Swagger UI: `http://localhost:8000/docs`

### 6. Ingest the Sample Document

```bash
curl -X POST "http://localhost:8000/ingest" \
     -H "accept: application/json" \
     -F "file=@sample_documents/furnace_vibration_maintenance_guide.pdf"
```

### 7. Run a Test Query

```bash
curl -X POST "http://localhost:8000/query" \
     -H "Content-Type: application/json" \
     -d '{"question": "What are the ISO vibration severity zones for rotating equipment?", "top_k": 5}'
```

---

## API Documentation

### GET /health

Returns system readiness and index statistics.

**Response:**
```json
{
  "status": "ok",
  "model_ready": true,
  "indexed_documents": 2,
  "total_chunks": 87,
  "uptime_seconds": 342.15
}
```

---

### POST /ingest

Upload a multimodal PDF for ingestion.

**Request:** `multipart/form-data` with `file` field (PDF only)

**Response (201 Created):**
```json
{
  "filename": "furnace_vibration_maintenance_guide.pdf",
  "text_chunks": 34,
  "table_chunks": 8,
  "image_chunks": 6,
  "total_chunks": 48,
  "processing_time_seconds": 12.34,
  "status": "success"
}
```

**Error Responses:**
- `400` — Not a PDF file, or empty file
- `409` — Filename already indexed (delete first)
- `500` — Internal parsing or embedding error

---

### POST /query

Ask a natural-language question about indexed documents.

**Request Body:**
```json
{
  "question": "What vibration alarm threshold applies to the quench oil pump?",
  "top_k": 5,
  "chunk_types": ["text", "table"]
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `question` | string | required | Your question (min 5 chars) |
| `top_k` | integer | 5 | Chunks to retrieve (1–20) |
| `chunk_types` | array | null | Filter to `text`, `table`, and/or `image` |

**Response (200 OK):**
```json
{
  "question": "What vibration alarm threshold applies to the quench oil pump?",
  "answer": "According to ISO 10816-3 Zone C/D boundary for machines in the 15–75 kW range, the alarm threshold for the quench oil pump is 7.1 mm/s RMS velocity...",
  "sources": [
    {
      "filename": "furnace_vibration_maintenance_guide.pdf",
      "page": 14,
      "chunk_type": "table",
      "chunk_id": "a3f1b2c4-...",
      "relevance_score": 0.912,
      "snippet": "| Machine Class | Zone A | Zone B | Zone C | Zone D |..."
    }
  ],
  "retrieval_time_seconds": 0.042,
  "generation_time_seconds": 1.231,
  "total_time_seconds": 1.273
}
```

---

### GET /documents

List all indexed documents with chunk statistics.

**Response:**
```json
{
  "documents": [
    {
      "filename": "furnace_vibration_maintenance_guide.pdf",
      "text_chunks": 34,
      "table_chunks": 8,
      "image_chunks": 6,
      "total_chunks": 48,
      "ingested_at": "2024-11-15T09:23:41"
    }
  ],
  "total_documents": 1
}
```

---

### DELETE /documents/{filename}

Remove all chunks for a document from the index.

**Response:**
```json
{
  "filename": "furnace_vibration_maintenance_guide.pdf",
  "chunks_removed": 48,
  "status": "deleted"
}
```

---

### GET /docs

FastAPI auto-generated Swagger/OpenAPI documentation. Available at `http://localhost:8000/docs` after starting the server.

---

## Screenshots

*(Screenshots are captured during system operation and stored in `screenshots/`)*

| # | Screenshot | Description |
|---|---|---|
| 1 | `screenshots/01_swagger_ui.png` | Swagger UI at `/docs` showing all 5 endpoints |
| 2 | `screenshots/02_ingest_success.png` | POST `/ingest` response with chunk counts |
| 3 | `screenshots/03_text_query.png` | Query retrieving text chunks about furnace atmosphere |
| 4 | `screenshots/04_table_query.png` | Query retrieving ISO vibration severity table |
| 5 | `screenshots/05_image_query.png` | Query retrieving FFT spectrum image summary |
| 6 | `screenshots/06_health_endpoint.png` | GET `/health` showing indexed document count |

---

## Limitations & Future Work

### Current Limitations

1. **Single-collection index**: All documents share one ChromaDB collection. For a large corpus (100+ PDFs), a per-category collection structure would improve retrieval precision.
2. **Image resolution dependency**: Very small images (decorative icons, small logos) below 5 KB are filtered out. Some meaningful small diagrams may be excluded.
3. **No re-ranking**: The system uses pure cosine similarity for retrieval. A cross-encoder re-ranker (e.g., `cross-encoder/ms-marco-MiniLM-L6-v2`) would improve precision for complex queries.
4. **Docling OCR speed**: On a CPU-only server, Docling's OCR step can take 30–60 seconds for dense scanned PDFs. An async ingestion queue would be needed for production.
5. **Table markdown fidelity**: Complex merged-cell tables may not convert to markdown perfectly. Production use would benefit from structured table storage (JSON with row/column metadata).

### Future Work

- **Hybrid search**: Combine dense vector search with BM25 sparse retrieval (reciprocal rank fusion) for better recall on technical abbreviations.
- **Conversation memory**: Extend `/query` to support multi-turn conversations with session context.
- **Anomaly alert integration**: Connect the RAG query interface to the plant's SCADA system — when a vibration alarm fires, the system could automatically retrieve and surface the relevant maintenance procedure.
- **PDF generation**: Generate maintenance work orders as PDFs, pre-filled with the RAG system's diagnosis and recommended action.
- **Fine-grained table retrieval**: Store tables as structured JSON metadata and support cell-level queries (e.g., "what is the value in row 'Zone C', column '15–75 kW'?").