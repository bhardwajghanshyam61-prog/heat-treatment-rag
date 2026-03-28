"""
Heat Treatment Furnace Predictive Maintenance - Multimodal RAG System
Student: GHANSHYAM | ID: 2024TM05062
BITS Pilani WILP - Multimodal RAG Bootcamp Assignment
"""

import time
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router
from src.api.models import HealthResponse
from src.retrieval.vector_store import VectorStore

# ── Application bootstrap ────────────────────────────────────────────────────
START_TIME = time.time()

app = FastAPI(
    title="Heat Treatment Furnace Predictive Maintenance RAG",
    description=(
        "Multimodal Retrieval-Augmented Generation system for vibration-based "
        "anomaly detection in carburizing furnaces. Ingests technical PDFs "
        "(text + tables + images) and answers maintenance queries with "
        "source-grounded responses."
    ),
    version="1.0.0",
    contact={"name": "Ghanshyam", "email": "2024TM05062@wilp.bits-pilani.ac.in"},
    license_info={"name": "BITS Pilani WILP Assignment"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Expose start time so health endpoint can compute uptime
app.state.start_time = START_TIME

app.include_router(router)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)