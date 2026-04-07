import { create } from "zustand";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface Citation {
  file_name: string;
  folder: string;
}

export interface StoredMessage {
  id: string;
  role: "user" | "assistant";
  /** Plain-text (or markdown) content of the message. */
  text: string;
  /** Source documents returned by the backend, stored separately from text. */
  citations?: Citation[];
  createdAt: Date;
}

export interface StoredThread {
  id: string;
  /** Displayed in the sidebar. Auto-derived from the first user message. */
  title: string | undefined;
  status: "regular" | "archived";
  messages: StoredMessage[];
  createdAt: Date;
}

interface ThreadStoreState {
  threads: StoredThread[];
  currentThreadId: string;
  /** Set of thread IDs currently awaiting a backend response. */
  runningThreads: Record<string, boolean>;
  /** False until the first DB load completes; drives the sidebar skeleton. */
  isHydrated: boolean;
  selectedModel: string;
}

interface ThreadStoreActions {
  /** Create a blank thread, switch to it, and return its id. */
  createThread: () => string;
  switchToThread: (id: string) => void;
  archiveThread: (id: string) => void;
  unarchiveThread: (id: string) => void;
  deleteThread: (id: string) => void;
  addMessage: (threadId: string, msg: StoredMessage) => void;
  updateMessage: (threadId: string, msgId: string, patch: Partial<Pick<StoredMessage, "text" | "citations">>) => void;
  trimMessagesAfter: (threadId: string, afterId: string | null) => void;
  setTitle: (threadId: string, title: string) => void;
  /** Mark a thread as running (true) or done (false/null). */
  setRunning: (threadId: string, running: boolean) => void;
  setModel: (model: string) => void;
  /** Bulk-replace store state from the DB on app mount. */
  loadFromDB: (threads: StoredThread[]) => void;
  setIsHydrated: (v: boolean) => void;
}

export type ThreadStore = ThreadStoreState & ThreadStoreActions;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function makeId(): string {
  return typeof crypto !== "undefined"
    ? crypto.randomUUID()
    : Math.random().toString(36).slice(2);
}

function newThread(): StoredThread {
  return {
    id: makeId(),
    title: undefined,
    status: "regular",
    messages: [],
    createdAt: new Date(),
  };
}

// ---------------------------------------------------------------------------
// Store
// ---------------------------------------------------------------------------

const initialThread = newThread();

export const useThreadStore = create<ThreadStore>((set, get) => ({
  threads: [initialThread],
  currentThreadId: initialThread.id,
  runningThreads: {},
  isHydrated: false,
  selectedModel: "Kyoritsu AI",

  createThread: () => {
    const thread = newThread();
    set((state) => ({
      threads: [thread, ...state.threads],
      currentThreadId: thread.id,
    }));
    return thread.id;
  },

  switchToThread: (id) => set({ currentThreadId: id }),

  archiveThread: (id) => {
    set((state) => {
      const updated = state.threads.map((t) =>
        t.id === id ? { ...t, status: "archived" as const } : t,
      );
      let newCurrentId = state.currentThreadId;
      if (state.currentThreadId === id) {
        const next = updated.find((t) => t.id !== id && t.status === "regular");
        newCurrentId = next?.id ?? "";
      }
      return { threads: updated, currentThreadId: newCurrentId };
    });
    // If no regular thread is active, create one
    const s = get();
    if (!s.threads.find((t) => t.id === s.currentThreadId && t.status === "regular")) {
      get().createThread();
    }
  },

  unarchiveThread: (id) =>
    set((state) => ({
      threads: state.threads.map((t) =>
        t.id === id ? { ...t, status: "regular" as const } : t,
      ),
    })),

  deleteThread: (id) => {
    set((state) => {
      const remaining = state.threads.filter((t) => t.id !== id);
      let newCurrentId = state.currentThreadId;
      if (state.currentThreadId === id) {
        newCurrentId = remaining.find((t) => t.status === "regular")?.id ?? "";
      }
      return { threads: remaining, currentThreadId: newCurrentId };
    });
    // If no regular threads remain, create one
    if (!get().threads.some((t) => t.status === "regular")) {
      get().createThread();
    }
  },

  addMessage: (threadId, msg) =>
    set((state) => ({
      threads: state.threads.map((t) =>
        t.id === threadId ? { ...t, messages: [...t.messages, msg] } : t,
      ),
    })),

  updateMessage: (threadId, msgId, patch) =>
    set((state) => ({
      threads: state.threads.map((t) =>
        t.id !== threadId ? t : {
          ...t,
          messages: t.messages.map((m) =>
            m.id !== msgId ? m : { ...m, ...patch },
          ),
        },
      ),
    })),

  trimMessagesAfter: (threadId, afterId) =>
    set((state) => ({
      threads: state.threads.map((t) => {
        if (t.id !== threadId) return t;
        if (!afterId) return { ...t, messages: [] };
        const idx = t.messages.findIndex((m) => m.id === afterId);
        if (idx === -1) return t;
        return { ...t, messages: t.messages.slice(0, idx + 1) };
      }),
    })),

  setTitle: (threadId, title) =>
    set((state) => ({
      threads: state.threads.map((t) =>
        t.id === threadId ? { ...t, title } : t,
      ),
    })),

  setRunning: (threadId, running) =>
    set((state) => {
      const next = { ...state.runningThreads };
      if (running) next[threadId] = true;
      else delete next[threadId];
      return { runningThreads: next };
    }),
  setModel: (model) => set({ selectedModel: model }),

  loadFromDB: (threads) =>
    set((state) => {
      // Prevent double-load (React StrictMode fires effects twice in dev).
      if (state.isHydrated) return state;

      // Preserve the current in-memory thread only if it is truly blank (no messages).
      // If currentThreadId points to a DB thread the user switched to before hydration
      // completes, we must NOT use that thread as the blank — it would be duplicated.
      const candidate = state.threads.find((t) => t.id === state.currentThreadId);
      const blank = candidate && candidate.messages.length === 0 ? candidate : newThread();

      if (threads.length === 0) {
        return { threads: [blank], currentThreadId: blank.id, isHydrated: true };
      }
      return {
        threads: [blank, ...threads],
        currentThreadId: blank.id,
        isHydrated: true,
      };
    }),

  setIsHydrated: (v) => set({ isHydrated: v }),
}));
