-- Migração 0002 (DOWN): reversão da tabela de memórias opcionais (T15)

DROP INDEX IF EXISTS idx_memories_contact_char_exp;
DROP TABLE IF EXISTS memories;
