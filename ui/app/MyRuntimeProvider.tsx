"use client";

import { useEffect, useRef } from "react";
import type { ReactNode } from "react";
import {
  AssistantRuntimeProvider,
  useExternalStoreRuntime,
  type ExternalStoreAdapter,
} from "@assistant-ui/react";
import { TooltipProvider } from "@/components/ui/tooltip";
import { useThreadStore, type Citation, type StoredMessage, type StoredThread } from "@/lib/thread-store";

const API_URL = process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8000";

function makeId(): string {
  return typeof crypto !== "undefined"
    ? crypto.randomUUID()
    : Math.random().toString(36).slice(2);
}

// ---------------------------------------------------------------------------
// Thin helpers for fire-and-forget DB writes via the Next.js API proxy.
// All errors are swallowed so a missing DB never breaks the UI.
// ---------------------------------------------------------------------------

function dbPost(path: string, body: unknown): void {
  fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }).catch((e) => console.warn("[db write]", path, e));
}

function dbPatch(path: string, body: unknown): void {
  fetch(path, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }).catch((e) => console.warn("[db patch]", path, e));
}

function dbDelete(path: string): void {
  fetch(path, { method: "DELETE" }).catch((e) =>
    console.warn("[db delete]", path, e),
  );
}

/** Upsert the thread, then write the message. */
function persistMessage(thread: StoredThread, msg: StoredMessage): void {
  const { messages: _msgs, ...threadMeta } = thread;
  dbPost("/api/threads", threadMeta);
  dbPost(`/api/threads/${thread.id}/messages`, msg);
}

// ---------------------------------------------------------------------------
// Provider
// ---------------------------------------------------------------------------

export function MyRuntimeProvider({
  children,
}: Readonly<{ children: ReactNode }>) {
  const store = useThreadStore();
  // Per-thread abort controllers so multiple sessions can run simultaneously.
  const abortsRef = useRef<Record<string, AbortController>>({});

  // ── Hydrate store from DB on mount ───────────────────────────────────────
  useEffect(() => {
    fetch("/api/threads")
      .then((r) => r.json())
      .then((data: { threads?: StoredThread[] }) => {
        useThreadStore.getState().loadFromDB(data.threads ?? []);
      })
      .catch(() => {
        // DB unavailable — unblock the UI so the in-memory store is usable.
        useThreadStore.getState().setIsHydrated(true);
      });
  }, []);

  const currentThread = store.threads.find((t) => t.id === store.currentThreadId);

  // ── Shared query helper ──────────────────────────────────────────────────

  async function runQuery(threadId: string, text: string) {
    const { selectedModel, threads } = useThreadStore.getState();
    const thread = threads.find((t) => t.id === threadId);

    // Build conversation history: all stored messages except the one just added.
    const history = (thread?.messages ?? [])
      .slice(0, -1)   // exclude the user message that was just appended
      .slice(-6)      // at most 6 previous turns
      .map((m) => ({ role: m.role, content: m.text }));

    useThreadStore.getState().setRunning(threadId, true);
    const abort = new AbortController();
    abortsRef.current[threadId] = abort;

    const assistantMsgId = makeId();
    const assistantMsgCreatedAt = new Date();

    try {
      const res = await fetch(`${API_URL}/app/v1/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          raw_query: text,
          model_name: selectedModel,
          conversation_history: history,
        }),
        signal: abort.signal,
      });

      if (!res.ok) throw new Error(`HTTP ${res.status}`);

      const reader = res.body!.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let accText = "";
      let citations: Citation[] | undefined;
      let messageAdded = false;

      outer: while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop()!; // keep any incomplete line

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const payload = line.slice(6).trim();
          if (payload === "[DONE]") break outer;

          let event: { type: string; content?: string; citations?: Citation[] };
          try { event = JSON.parse(payload); } catch { continue; }

          if (event.type === "token" && event.content) {
            accText += event.content;
            if (!messageAdded) {
              // Add the placeholder on first token so the dots disappear
              useThreadStore.getState().addMessage(threadId, {
                id: assistantMsgId,
                role: "assistant",
                text: accText,
                createdAt: assistantMsgCreatedAt,
              });
              useThreadStore.getState().setRunning(threadId, false);
              messageAdded = true;
            } else {
              useThreadStore.getState().updateMessage(threadId, assistantMsgId, { text: accText });
            }
          } else if (event.type === "done") {
            citations = Array.isArray(event.citations) && event.citations.length > 0
              ? event.citations
              : undefined;
            if (citations) {
              useThreadStore.getState().updateMessage(threadId, assistantMsgId, { citations });
            }
          } else if (event.type === "error") {
            accText = event.content ?? "Internal Server Error";
            if (!messageAdded) {
              useThreadStore.getState().addMessage(threadId, {
                id: assistantMsgId,
                role: "assistant",
                text: accText,
                createdAt: assistantMsgCreatedAt,
              });
              messageAdded = true;
            } else {
              useThreadStore.getState().updateMessage(threadId, assistantMsgId, { text: accText });
            }
          }
        }
      }

      // Persist the final message
      const finalMsg: StoredMessage = {
        id: assistantMsgId,
        role: "assistant",
        text: accText,
        citations,
        createdAt: assistantMsgCreatedAt,
      };
      const updatedThread = useThreadStore.getState().threads.find((t) => t.id === threadId);
      if (updatedThread) persistMessage(updatedThread, finalMsg);

    } catch (e: unknown) {
      if (e instanceof Error && e.name === "AbortError") return;
      const msg = e instanceof Error ? e.message : "不明なエラー";
      const errMsg: StoredMessage = {
        id: makeId(),
        role: "assistant",
        text: "通信エラーが発生しました: " + msg,
        createdAt: new Date(),
      };
      useThreadStore.getState().addMessage(threadId, errMsg);
      const updatedThread = useThreadStore.getState().threads.find((t) => t.id === threadId);
      if (updatedThread) persistMessage(updatedThread, errMsg);
    } finally {
      useThreadStore.getState().setRunning(threadId, false);
      delete abortsRef.current[threadId];
    }
  }

  // ── ExternalStoreAdapter ─────────────────────────────────────────────────

  const adapter: ExternalStoreAdapter<StoredMessage> = {
    isRunning: !!store.runningThreads[store.currentThreadId],

    messages: currentThread?.messages ?? [],

    convertMessage: (msg: StoredMessage) => ({
      id: msg.id,
      role: msg.role,
      content: [{ type: "text" as const, text: msg.text }],
      createdAt: msg.createdAt,
      ...(msg.role === "assistant"
        ? { status: { type: "complete" as const, reason: "stop" as const } }
        : { attachments: [] }),
    }),

    onNew: async (message) => {
      const { currentThreadId, threads, addMessage, setTitle } =
        useThreadStore.getState();

      const thread = threads.find((t) => t.id === currentThreadId);

      const text = (message.content as Array<{ type: string; text?: string }>)
        .filter((c) => c.type === "text")
        .map((c) => c.text ?? "")
        .join("");

      const userMsg: StoredMessage = {
        id: makeId(),
        role: "user",
        text,
        createdAt: new Date(),
      };

      addMessage(currentThreadId, userMsg);

      // Auto-title + persist title
      if (!thread?.title && text) {
        const title = text.length > 45 ? text.slice(0, 45) + "…" : text;
        setTitle(currentThreadId, title);
        dbPatch(`/api/threads/${currentThreadId}`, { action: "setTitle", title });
      }

      // Write-through: persist user message (upserts thread first)
      const freshThread = useThreadStore.getState().threads.find((t) => t.id === currentThreadId);
      if (freshThread) persistMessage(freshThread, userMsg);

      await runQuery(currentThreadId, text);
    },

    onEdit: async (message) => {
      const { currentThreadId, threads, addMessage } = useThreadStore.getState();
      const thread = threads.find((t) => t.id === currentThreadId);
      if (!thread) return;

      const afterId = message.parentId ?? null;
      useThreadStore.getState().trimMessagesAfter(currentThreadId, afterId);
      dbDelete(`/api/threads/${currentThreadId}/messages?after=${afterId ?? ""}`);

      const text = (message.content as Array<{ type: string; text?: string }>)
        .filter((c) => c.type === "text")
        .map((c) => c.text ?? "")
        .join("");

      const userMsg: StoredMessage = {
        id: makeId(),
        role: "user",
        text,
        createdAt: new Date(),
      };

      addMessage(currentThreadId, userMsg);
      const freshThread = useThreadStore.getState().threads.find((t) => t.id === currentThreadId);
      if (freshThread) persistMessage(freshThread, userMsg);

      await runQuery(currentThreadId, text);
    },

    onReload: async (parentId) => {
      const { currentThreadId, threads } = useThreadStore.getState();
      const thread = threads.find((t) => t.id === currentThreadId);
      if (!thread) return;

      useThreadStore.getState().trimMessagesAfter(currentThreadId, parentId ?? null);
      dbDelete(`/api/threads/${currentThreadId}/messages?after=${parentId ?? ""}`);

      const trimmed = useThreadStore
        .getState()
        .threads.find((t) => t.id === currentThreadId)?.messages ?? [];
      const lastUser = [...trimmed].reverse().find((m) => m.role === "user");
      if (!lastUser) return;

      await runQuery(currentThreadId, lastUser.text);
    },

    onCancel: async () => {
      const { currentThreadId } = useThreadStore.getState();
      abortsRef.current[currentThreadId]?.abort();
      delete abortsRef.current[currentThreadId];
      useThreadStore.getState().setRunning(currentThreadId, false);
    },

    adapters: {
      threadList: {
        threadId: store.currentThreadId,
        // Show skeleton in sidebar until DB hydration completes.
        isLoading: !store.isHydrated,

        threads: store.threads
          .filter((t) => t.status === "regular")
          .map((t) => ({ id: t.id, status: "regular" as const, title: t.title })),

        archivedThreads: store.threads
          .filter((t) => t.status === "archived")
          .map((t) => ({ id: t.id, status: "archived" as const, title: t.title })),

        onSwitchToNewThread: () => {
          const newId = useThreadStore.getState().createThread();
          const newThread = useThreadStore.getState().threads.find((t) => t.id === newId);
          if (newThread) {
            const { messages: _msgs, ...meta } = newThread;
            dbPost("/api/threads", meta);
          }
        },

        onSwitchToThread: (id: string) => {
          useThreadStore.getState().switchToThread(id);
        },

        onArchive: (id: string) => {
          useThreadStore.getState().archiveThread(id);
          dbPatch(`/api/threads/${id}`, { action: "archive" });
        },

        onUnarchive: (id: string) => {
          useThreadStore.getState().unarchiveThread(id);
          dbPatch(`/api/threads/${id}`, { action: "unarchive" });
        },

        onDelete: (id: string) => {
          useThreadStore.getState().deleteThread(id);
          dbDelete(`/api/threads/${id}`);
        },
      },
    },
  };

  const runtime = useExternalStoreRuntime(adapter);

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <TooltipProvider>{children}</TooltipProvider>
    </AssistantRuntimeProvider>
  );
}
