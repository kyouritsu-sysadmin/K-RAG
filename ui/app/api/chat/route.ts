export async function POST(req: Request) {
  const { messages } = await req.json();

  // TODO: Replace with your actual local backend logic
  // For example, calling your Python RAG backend:
  // const response = await fetch("http://localhost:8000/api/chat", {
  //   method: "POST",
  //   headers: { "Content-Type": "application/json" },
  //   body: JSON.stringify({ messages })
  // });
  // const data = await response.json();
  // return Response.json({ text: data.response });

  return Response.json({
    text: "Hello! This is a response from the local backend."
  });
}
