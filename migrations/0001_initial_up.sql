-- Migração 0001 (UP): esquema mínimo de persistência do Simulador Senna (CONTRATOS.md / T05)
-- Compatível com SQLite (testes descartáveis offline) e PostgreSQL (laboratório/piloto).

CREATE TABLE IF NOT EXISTS contacts (
    id TEXT PRIMARY KEY,
    instance TEXT NOT NULL,
    external_ref_protected TEXT NOT NULL,
    allowed INTEGER NOT NULL DEFAULT 0,
    memory_opt_in INTEGER NOT NULL DEFAULT 0,
    deleted_at TEXT,
    UNIQUE (instance, external_ref_protected)
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    contact_id TEXT NOT NULL REFERENCES contacts(id),
    character_id TEXT NOT NULL,
    version TEXT NOT NULL DEFAULT 'v1',
    UNIQUE (contact_id, character_id)
);

CREATE TABLE IF NOT EXISTS turns (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id),
    channel TEXT NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'completed',
    occurred_at TEXT NOT NULL,
    expires_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_turns_conversation_occurred
    ON turns (conversation_id, occurred_at);

CREATE TABLE IF NOT EXISTS inbox (
    instance TEXT NOT NULL,
    event_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    lease_until TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    payload_ref TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (instance, event_id)
);

CREATE INDEX IF NOT EXISTS idx_inbox_status_lease
    ON inbox (status, lease_until);

CREATE TABLE IF NOT EXISTS outbox (
    instance TEXT NOT NULL,
    event_id TEXT NOT NULL,
    parte INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending',
    provider_ref TEXT,
    payload_text TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (instance, event_id, parte)
);

CREATE INDEX IF NOT EXISTS idx_outbox_status
    ON outbox (status);

CREATE TABLE IF NOT EXISTS calls (
    instance TEXT NOT NULL,
    call_id TEXT NOT NULL,
    conversation_id TEXT REFERENCES conversations(id),
    state TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    reason TEXT,
    PRIMARY KEY (instance, call_id)
);
