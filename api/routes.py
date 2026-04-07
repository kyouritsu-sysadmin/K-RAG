import json
import logging
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from api.schema import ChatRequest
from agent.graph import create_context_graph
from agent.nodes.analyst import analyze_astream


logger = logging.getLogger("app router")


base_router = APIRouter(prefix = '/app')
chat_router = APIRouter(prefix = '/app/v1')

@base_router.get('/')
async def main():
    return {
        'message': 'Welcome to the Multi-Agentic RAG API'
    }


@chat_router.post('/chat')
@chat_router.post('/chat/stream')
async def chat_stream(query: ChatRequest):
    """Streaming chat endpoint — returns Server-Sent Events with token deltas."""
    user_query = query.raw_query
    model_name = query.model_name or "Kyoritsu AI"
    history = [m.model_dump() for m in query.conversation_history]

    async def generate():
        try:
            # Signal the client that the pipeline has started
            yield f"data: {json.dumps({'type': 'start'})}\n\n"

            context_graph = create_context_graph()
            result = await context_graph.ainvoke(input={
                "raw_query": user_query,
                "model_name": model_name,
                "conversation_history": history,
            })

            # no_results / guardrail path — final_answer is already set
            if result.get("final_answer"):
                answer = result["final_answer"]
                # Stream the pre-built answer in small chunks to keep UI smooth
                chunk_size = 8
                for i in range(0, len(answer), chunk_size):
                    yield f"data: {json.dumps({'type': 'token', 'content': answer[i:i+chunk_size]})}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'citations': result.get('citations', [])})}\n\n"
                yield "data: [DONE]\n\n"
                return

            async for chunk in analyze_astream(result):
                if isinstance(chunk, str):
                    yield f"data: {json.dumps({'type': 'token', 'content': chunk})}\n\n"
                elif isinstance(chunk, dict) and chunk.get("type") == "done":
                    yield f"data: {json.dumps(chunk)}\n\n"

            yield "data: [DONE]\n\n"

        except Exception:
            logger.exception("Streaming RAG pipeline error")
            yield f"data: {json.dumps({'type': 'error', 'content': 'Internal Server Error'})}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
