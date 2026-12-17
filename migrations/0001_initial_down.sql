-- Migração 0001 (DOWN): reversão completa do esquema inicial (T05)

DROP TABLE IF EXISTS calls;
DROP INDEX IF EXISTS idx_outbox_status;
DROP TABLE IF EXISTS outbox;
DROP INDEX IF EXISTS idx_inbox_status_lease;
DROP TABLE IF EXISTS inbox;
DROP INDEX IF EXISTS idx_turns_conversation_occurred;
DROP TABLE IF EXISTS turns;
DROP TABLE IF EXISTS conversations;
DROP TABLE IF EXISTS contacts;
