"""
LLM wrapper for answer generation.

Selected model: **Google Gemini 1.5 Flash** (text generation)

Rationale:
  - Same API key as the VLM (single GEMINI_API_KEY env var)
  - Context window of 1 M tokens — easily handles large retrieved chunks
  - Instruction-following quality is excellent for technical Q&A
  - Free tier is generous for assignment/demo workloads

Fallback: If no key is set, a mock LLM returns a templated response so the
API remains functional (useful for endpoint testing without credentials).
"""

from __future__ import annotations

import logging
import os
from typing import List, Dict

logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = """You are an expert maintenance engineer specialising in heat treatment furnaces,
carburizing processes, and vibration-based predictive maintenance for industrial gearboxes and
rear axles. Your role is to answer questions based ONLY on the retrieved context below.

Rules:
1. Answer factually using the provided context. Do NOT hallucinate or add information not present.
2. If the context does not contain enough information to answer, say so explicitly.
3. When referencing data from a table, clearly state the table values.
4. When referencing a diagram or image summary, describe what was observed.
5. Use technical terminology appropriate for a maintenance engineer (ISO standards, RMS velocity,
   FFT spectrum, case depth, hardness HRC/HV, etc.) where relevant.
6. Structure your answer clearly. Use bullet points for multi-part answers.

Retrieved context:
{context}
"""


class LLMModel:
    """
    Wraps Gemini 1.5 Flash for grounded answer generation.
    """

    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY")
        self._client = None

        if self.api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self._client = genai.GenerativeModel(
                    "gemini-1.5-flash",
                    generation_config={
                        "temperature": 0.1,      # Low temperature for factual accuracy
                        "max_output_tokens": 1024,
                    },
                )
                logger.info("Gemini 1.5 Flash LLM initialised.")
            except ImportError:
                logger.warning("google-generativeai not installed.")

    def generate(self, question: str, context_chunks: List[Dict]) -> str:
        """
        Generate a grounded answer for *question* using *context_chunks*.

        Parameters
        ----------
        question : str            The user's natural-language question.
        context_chunks : list     Retrieved chunk dicts (must have 'content' key).

        Returns
        -------
        str  The LLM-generated answer.
        """
        # Build context string with chunk type labels for transparency
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            ctype = chunk.get("chunk_type", "text").upper()
            page = chunk.get("page", "?")
            fname = chunk.get("filename", "unknown")
            snippet = chunk.get("content", "")
            context_parts.append(
                f"[{i}] [{ctype}] (File: {fname}, Page: {page})\n{snippet}"
            )

        context_str = "\n\n---\n\n".join(context_parts)
        system = _SYSTEM_PROMPT.format(context=context_str)
        full_prompt = f"{system}\n\nQuestion: {question}\n\nAnswer:"

        if self._client is None:
            return self._mock_answer(question, context_chunks)

        try:
            response = self._client.generate_content(full_prompt)
            return response.text.strip()
        except Exception as exc:
            logger.error("LLM generation failed: %s", exc)
            return f"Generation error: {exc}. Please check your GEMINI_API_KEY."

    @staticmethod
    def _mock_answer(question: str, chunks: List[Dict]) -> str:
        """Fallback when no API key is configured."""
        sources = ", ".join(
            f"{c.get('filename','?')} p.{c.get('page','?')}" for c in chunks[:3]
        )
        return (
            f"[MOCK — set GEMINI_API_KEY for real answers]\n\n"
            f"Question: '{question}'\n"
            f"Retrieved {len(chunks)} chunks from: {sources}\n\n"
            "Based on the retrieved context, the system found relevant information "
            "in the above sources. Configure GEMINI_API_KEY to get an actual answer."
        )