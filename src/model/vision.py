"""
Vision Language Model (VLM) wrapper for image summarisation.

Selected model: **Google Gemini 1.5 Flash** via the google-generativeai SDK.

Rationale:
  - Excellent at reading charts, FFT spectrums, and engineering diagrams
  - Free tier supports 15 requests/minute — sufficient for batch ingestion
  - Multimodal input API is simple: pass base64 image + text prompt

Fallback: If GEMINI_API_KEY is not set, the module uses a local
descriptive placeholder so development can proceed without a key.
"""

from __future__ import annotations

import base64
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

_FALLBACK_SUMMARY = (
    "[Image summary unavailable — set GEMINI_API_KEY to enable VLM summarisation. "
    "This image likely contains equipment diagram, vibration chart, or FFT spectrum "
    "from the heat treatment furnace documentation.]"
)


class VisionModel:
    """
    Wraps the Gemini Flash vision API to generate text summaries of images.

    Usage::

        vm = VisionModel()
        summary = vm.summarise(image_bytes=raw_png, context_hint="FFT chart from furnace doc")
    """

    def __init__(self) -> None:
        self.api_key: Optional[str] = os.getenv("GEMINI_API_KEY")
        self._client = None

        if self.api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self._client = genai.GenerativeModel("gemini-1.5-flash")
                logger.info("Gemini 1.5 Flash VLM initialised.")
            except ImportError:
                logger.warning(
                    "google-generativeai not installed. "
                    "Run: pip install google-generativeai"
                )
        else:
            logger.warning(
                "GEMINI_API_KEY not set. Image summarisation will use placeholder text."
            )

    def summarise(
        self,
        image_bytes: bytes,
        context_hint: str = "",
    ) -> str:
        """
        Generate a descriptive text summary of an image.

        Parameters
        ----------
        image_bytes : bytes  Raw PNG/JPEG image data.
        context_hint : str   Domain hint to steer the VLM description.

        Returns
        -------
        str  Text summary suitable for embedding.
        """
        if self._client is None:
            return _FALLBACK_SUMMARY

        try:
            import google.generativeai as genai
            from PIL import Image
            import io

            pil_img = Image.open(io.BytesIO(image_bytes))

            prompt = (
                f"You are a technical analyst specialising in industrial maintenance. "
                f"Context: {context_hint}\n\n"
                "Describe this image in detail. If it is a chart or graph, "
                "describe the axes, values, trends, and any anomalies visible. "
                "If it is an equipment diagram, name the components and their relationships. "
                "If it contains a table, transcribe its contents. "
                "Be precise and use technical language appropriate for a maintenance engineer."
            )

            response = self._client.generate_content([prompt, pil_img])
            return response.text.strip()

        except Exception as exc:
            logger.error("VLM summarisation failed: %s", exc)
            return f"[Image summary failed: {exc}] " + _FALLBACK_SUMMARY