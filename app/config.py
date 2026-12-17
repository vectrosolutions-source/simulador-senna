"""Configuração da aplicação com modo simulado como padrão seguro (T03)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Settings:
    app_env: str = "sim"
    instance_name: str = "lab"
    gateway_mode: str = "sim"
    gateway_secret: str = ""
    allowed_contacts: frozenset[str] = field(default_factory=lambda: frozenset({"u1"}))
    max_call_seconds: int = 600
    monthly_limit: float = 0.0
    memory_enabled: bool = False
    calls_enabled: bool = True

    @property
    def is_simulated(self) -> bool:
        return self.app_env == "sim" or self.gateway_mode == "sim"

    @classmethod
    def from_env(cls) -> Settings:
        raw_contacts = os.getenv("ALLOWED_CONTACTS", "u1")
        contacts = frozenset(c.strip() for c in raw_contacts.split(",") if c.strip())
        return cls(
            app_env=os.getenv("APP_ENV", "sim"),
            instance_name=os.getenv("EVOGO_CLIENT_NAME", "lab"),
            gateway_mode=os.getenv("GATEWAY_MODE", "sim"),
            gateway_secret=os.getenv("GATEWAY_SECRET", ""),
            allowed_contacts=contacts,
            max_call_seconds=int(os.getenv("MAX_CALL_SECONDS", "600")),
            monthly_limit=float(os.getenv("MONTHLY_LIMIT", "0")),
            memory_enabled=os.getenv("MEMORY_ENABLED", "false").lower() == "true",
            calls_enabled=os.getenv("CALLS_ENABLED", "true").lower() == "true",
        )
