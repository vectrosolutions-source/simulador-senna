"""Pacote de provedores de diálogo (T07)."""

from app.providers.factory import build_service
from app.providers.fake import FakeProvider
from app.providers.gemini import ALLOWED_GEMINI_MODEL, GeminiProvider

__all__ = [
    "ALLOWED_GEMINI_MODEL",
    "FakeProvider",
    "GeminiProvider",
    "build_service",
]
