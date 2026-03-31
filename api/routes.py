import logging
from fastapi import HTTPException, APIRouter
from api.schema import ChatRequest, ChatResponse
from agent.graph import create_graph


logger = logging.getLogger("app router")




base_router = APIRouter(prefix = '/app')
chat_router = APIRouter(prefix = '/app/v1')

@base_router.get('/')
async def main():
    return {
        'message': 'Welcome to the Multi-Agentic RAG API'
    }


# @base_router.get('/health-check')
# async def health_check():

#     try: 
#         response = requests.get('http://localhost:2375/v1.43/containers/json')
#         response.raise_for_status()

#         containers = response.json()

#         rag_container = any(c['Names'] == '/' for c in containers)
        
#         return {
#             'status': 'ok',
#             'rag_container': containers
#         }
#     except Exception as e:
#         return {
#             'status': 'error',
#             'message': str(e)
#         }


@chat_router.post('/chat', response_model = ChatResponse)
async def chat(query: ChatRequest):
    '''
    This post will work once user Post his queries to the UI via button\
        likely to work once you hit the button.
    '''
    logger.info("Received query from user")

    try: 
        user_query = query.raw_query
        model_name = query.model_name or "Kyoritsu AI"

        graph = create_graph()

        result = await graph.ainvoke(input={"raw_query": user_query, "model_name": model_name})

        return ChatResponse(
            answers = result['final_answer'],
            citations = result['citations']
        )

    except Exception as e:

        logger.exception("RAG pipeline error")

        raise HTTPException(
            status_code = 500,
            detail = "Internal Server Error"
        )