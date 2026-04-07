/**
 * db-adapter.ts
 *
 * PostgreSQL persistence layer for threads and messages.
 *
 * Setup:
 *   1. npm install pg @types/pg
 *   2. Set DATABASE_URL in .env.local
 *   3. Run the schema SQL below once against your database.
 *
 * Schema:
 *
 *   CREATE TABLE IF NOT EXISTS threads (
 *     id          TEXT PRIMARY KEY,
 *     user_id     TEXT NOT NULL DEFAULT 'global-user',
 *     title       TEXT,
 *     status      TEXT NOT NULL DEFAULT 'regular',
 *     created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
 *   );
 *
 *   CREATE TABLE IF NOT EXISTS messages (
 *     id          TEXT PRIMARY KEY,
 *     thread_id   TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
 *     role        TEXT NOT NULL,
 *     text        TEXT NOT NULL,
 *     citations   JSONB,
 *     created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
 *   );
 */

import type { StoredThread, StoredMessage } from "@/lib/thread-store";
import { Pool } from "pg";

// ---------------------------------------------------------------------------
// Shared interface
// ---------------------------------------------------------------------------

export interface ThreadRepository {
  /** Return all threads for a user (regular + archived), messages included. */
  listThreads(userId: string): Promise<StoredThread[]>;
  /** Upsert a thread — safe to call even if it already exists. */
  createThread(thread: Omit<StoredThread, "messages">): Promise<void>;
  /** Change a thread's status to "archived". */
  archiveThread(threadId: string): Promise<void>;
  /** Change a thread's status back to "regular". */
  unarchiveThread(threadId: string): Promise<void>;
  /** Permanently remove a thread and all its messages. */
  deleteThread(threadId: string): Promise<void>;
  /** Update the display title of a thread. */
  setTitle(threadId: string, title: string): Promise<void>;
  /** Append a single message to a thread. */
  addMessage(threadId: string, msg: StoredMessage): Promise<void>;
  /** Return all messages for a thread, ordered by created_at asc. */
  getMessages(threadId: string): Promise<StoredMessage[]>;
  /**
   * Delete all messages after (exclusive) the message with afterId.
   * If afterId is null, delete ALL messages in the thread.
   */
  trimMessagesAfter(threadId: string, afterId: string | null): Promise<void>;
}

// ---------------------------------------------------------------------------
// PostgreSQL adapter
// ---------------------------------------------------------------------------

// Lazy-initialised pool — no error at import time if DATABASE_URL is unset.
let _pool: Pool | null = null;

function getPool(): Pool {
  if (!_pool) {
    _pool = new Pool({
      connectionString: process.env.DATABASE_URL,
      max: 10,
      idleTimeoutMillis: 30_000,
    });
  }
  return _pool;
}

export const postgresThreadRepository: ThreadRepository = {
  async listThreads(userId) {
    const pool = getPool();

    const { rows: threadRows } = await pool.query<{
      id: string;
      title: string | null;
      status: string;
      createdAt: Date;
    }>(
      `SELECT id, title, status, created_at AS "createdAt"
       FROM threads
       WHERE user_id = $1
       ORDER BY created_at DESC`,
      [userId],
    );

    if (threadRows.length === 0) return [];

    const threadIds = threadRows.map((t) => t.id);

    type MsgRow = {
      id: string;
      threadId: string;
      role: string;
      text: string;
      citations: StoredMessage["citations"] | null;
      createdAt: Date;
    };

    const { rows: msgRows } = await pool.query<MsgRow>(
      `SELECT id, thread_id AS "threadId", role, text, citations, created_at AS "createdAt"
       FROM messages
       WHERE thread_id = ANY($1::text[])
       ORDER BY created_at ASC`,
      [threadIds],
    );

    type ThreadRow = { id: string; title: string | null; status: string; createdAt: Date };

    return (threadRows as ThreadRow[]).map((t) => ({
      id: t.id,
      title: t.title ?? undefined,
      status: t.status as "regular" | "archived",
      createdAt: t.createdAt,
      messages: (msgRows as MsgRow[])
        .filter((m) => m.threadId === t.id)
        .map((m) => ({
          id: m.id,
          role: m.role as "user" | "assistant",
          text: m.text,
          citations: m.citations ?? undefined,
          createdAt: m.createdAt,
        })),
    }));
  },

  async createThread(thread) {
    const pool = getPool();
    await pool.query(
      `INSERT INTO threads (id, user_id, title, status, created_at)
       VALUES ($1, $2, $3, $4, $5)
       ON CONFLICT (id) DO NOTHING`,
      [thread.id, "global-user", thread.title ?? null, thread.status, thread.createdAt],
    );
  },

  async archiveThread(threadId) {
    const pool = getPool();
    await pool.query(
      `UPDATE threads SET status = 'archived' WHERE id = $1`,
      [threadId],
    );
  },

  async unarchiveThread(threadId) {
    const pool = getPool();
    await pool.query(
      `UPDATE threads SET status = 'regular' WHERE id = $1`,
      [threadId],
    );
  },

  async deleteThread(threadId) {
    const pool = getPool();
    // Messages are CASCADE-deleted by the FK constraint.
    await pool.query(`DELETE FROM threads WHERE id = $1`, [threadId]);
  },

  async setTitle(threadId, title) {
    const pool = getPool();
    await pool.query(
      `UPDATE threads SET title = $1 WHERE id = $2`,
      [title, threadId],
    );
  },

  async addMessage(threadId, msg) {
    const pool = getPool();
    await pool.query(
      `INSERT INTO messages (id, thread_id, role, text, citations, created_at)
       VALUES ($1, $2, $3, $4, $5::jsonb, $6)
       ON CONFLICT (id) DO NOTHING`,
      [
        msg.id,
        threadId,
        msg.role,
        msg.text,
        msg.citations ? JSON.stringify(msg.citations) : null,
        msg.createdAt,
      ],
    );
  },

  async getMessages(threadId) {
    const pool = getPool();
    type MsgRow = {
      id: string;
      role: string;
      text: string;
      citations: StoredMessage["citations"] | null;
      createdAt: Date;
    };
    const { rows } = await pool.query<MsgRow>(
      `SELECT id, role, text, citations, created_at AS "createdAt"
       FROM messages
       WHERE thread_id = $1
       ORDER BY created_at ASC`,
      [threadId],
    );
    return (rows as MsgRow[]).map((r) => ({
      id: r.id,
      role: r.role as "user" | "assistant",
      text: r.text,
      citations: r.citations ?? undefined,
      createdAt: r.createdAt,
    }));
  },

  async trimMessagesAfter(threadId, afterId) {
    const pool = getPool();
    if (!afterId) {
      await pool.query(`DELETE FROM messages WHERE thread_id = $1`, [threadId]);
      return;
    }
    await pool.query(
      `DELETE FROM messages
       WHERE thread_id = $1
         AND created_at > (
           SELECT created_at FROM messages WHERE id = $2
         )`,
      [threadId, afterId],
    );
  },
};
