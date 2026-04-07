import { postgresThreadRepository } from "@/lib/db-adapter";
import type { StoredThread } from "@/lib/thread-store";

const USER_ID = "global-user";

/** GET /api/threads — return all threads with their messages */
export async function GET() {
  try {
    const threads = await postgresThreadRepository.listThreads(USER_ID);
    return Response.json({ threads });
  } catch (err) {
    console.error("[GET /api/threads]", err);
    return Response.json({ threads: [] }, { status: 500 });
  }
}

/** POST /api/threads — upsert a thread (safe to call multiple times) */
export async function POST(request: Request) {
  try {
    const body = (await request.json()) as Omit<StoredThread, "messages">;
    await postgresThreadRepository.createThread(body);
    return Response.json({ ok: true });
  } catch (err) {
    console.error("[POST /api/threads]", err);
    return Response.json({ ok: false }, { status: 500 });
  }
}
