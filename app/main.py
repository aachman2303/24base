import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routers import admin, embed, libraries, base24
from app.core import configure_logging
from app.vector_index import HAS_NUMPY

WEB_DIR = Path(__file__).resolve().parent / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    yield
    from app.api.routers.embed import close_http_client

    await close_http_client()


def create_app() -> FastAPI:
    app = FastAPI(
        title="24base — In-Memory Vector & Data Engine (PS-10)",
        version="2.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "service": "24base",
                "pid": os.getpid(),
                "role": os.getenv("BASE24_ROLE", "primary"),
                "node_id": os.getenv("BASE24_NODE_ID", "primary"),
                "simd_backend": (
                    "numpy-float32-simd" if HAS_NUMPY else "array-float32-stdlib"
                ),
            }
        )

    app.include_router(libraries.router, prefix="/libraries", tags=["libraries"])
    app.include_router(admin.router, prefix="/admin", tags=["admin"])
    app.include_router(embed.router, prefix="/embeddings", tags=["embeddings"])
    app.include_router(base24.router, prefix="/24base", tags=["24base"])

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_console() -> FileResponse:
            return FileResponse(str(WEB_DIR / "index.html"))

    return app


app = create_app()
