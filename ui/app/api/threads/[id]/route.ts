import { postgresThreadRepository } from "@/lib/db-adapter";

type Ctx = { params: Promise<{ id: string }> };

/** PATCH /api/threads/[id] — archive | unarchive | setTitle */
export async function PATCH(request: Request, { params }: Ctx) {
  const { id } = await params;
  try {
    const body = (await request.json()) as
      | { action: "archive" | "unarchive" }
      | { action: "setTitle"; title: string };

    if (body.action === "archive") {
      await postgresThreadRepository.archiveThread(id);
    } else if (body.action === "unarchive") {
      await postgresThreadRepository.unarchiveThread(id);
    } else if (body.action === "setTitle") {
      await postgresThreadRepository.setTitle(id, body.title);
    }
    return Response.json({ ok: true });
  } catch (err) {
    console.error(`[PATCH /api/threads/${id}]`, err);
    return Response.json({ ok: false }, { status: 500 });
  }
}

/** DELETE /api/threads/[id] — permanently remove thread and all messages */
export async function DELETE(_req: Request, { params }: Ctx) {
  const { id } = await params;
  try {
    await postgresThreadRepository.deleteThread(id);
    return Response.json({ ok: true });
  } catch (err) {
    console.error(`[DELETE /api/threads/${id}]`, err);
    return Response.json({ ok: false }, { status: 500 });
  }
}
