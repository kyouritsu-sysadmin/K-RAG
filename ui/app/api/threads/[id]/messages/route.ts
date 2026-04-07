import { postgresThreadRepository } from "@/lib/db-adapter";
import type { StoredMessage } from "@/lib/thread-store";
import type { NextRequest } from "next/server";

type Ctx = { params: Promise<{ id: string }> };

/** GET /api/threads/[id]/messages — return all messages for a thread */
export async function GET(_req: Request, { params }: Ctx) {
  const { id } = await params;
  try {
    const messages = await postgresThreadRepository.getMessages(id);
    return Response.json({ messages });
  } catch (err) {
    console.error(`[GET /api/threads/${id}/messages]`, err);
    return Response.json({ messages: [] }, { status: 500 });
  }
}

/** POST /api/threads/[id]/messages — append one message */
export async function POST(request: Request, { params }: Ctx) {
  const { id } = await params;
  try {
    const msg = (await request.json()) as StoredMessage;
    await postgresThreadRepository.addMessage(id, msg);
    return Response.json({ ok: true });
  } catch (err) {
    console.error(`[POST /api/threads/${id}/messages]`, err);
    return Response.json({ ok: false }, { status: 500 });
  }
}

/**
 * DELETE /api/threads/[id]/messages?after=<messageId>
 * Trims all messages after the given message ID.
 * If no `after` param, deletes ALL messages in the thread.
 */
export async function DELETE(request: NextRequest, { params }: Ctx) {
  const { id } = await params;
  const afterId = request.nextUrl.searchParams.get("after") ?? null;
  try {
    await postgresThreadRepository.trimMessagesAfter(id, afterId);
    return Response.json({ ok: true });
  } catch (err) {
    console.error(`[DELETE /api/threads/${id}/messages]`, err);
    return Response.json({ ok: false }, { status: 500 });
  }
}
