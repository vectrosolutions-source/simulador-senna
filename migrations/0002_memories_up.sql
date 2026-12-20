-- Migração 0002 (UP): tabela de memórias opcionais por contato e personagem (CONTRATOS.md / T15)

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    contact_id TEXT NOT NULL REFERENCES contacts(id),
    character_id TEXT NOT NULL,
    source_turn_id TEXT,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memories_contact_char_exp
    ON memories (contact_id, character_id, expires_at);
