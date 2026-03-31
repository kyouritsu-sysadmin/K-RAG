from inspect import CO_COROUTINE
from fastapi import FastAPI 
from fastapi.middleware.cors import CORSMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware
from api.routes import base_router, chat_router 



app = FastAPI(
    title = "K-RAG",
    description = "Multi-Agentic RAG API for Kyoritsu",
    version = "1.0.0"
)

app.add_middleware(ProxyHeadersMiddleware, trusted_hosts = '*')
app.add_middleware(CORSMiddleware, allow_origins = ['http://localhost:3000'], allow_credentials = True, allow_methods = ['*'], allow_headers = ['*'])

app.include_router(base_router)
app.include_router(chat_router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, port = 8000)