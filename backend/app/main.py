from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.api import api_router
from app.core.config import settings


def _parse_cors(origins: str) -> list[str]:
    return [o.strip() for o in origins.split(",") if o.strip()]


app = FastAPI(title=settings.app_name)

is_dev = settings.app_env.lower() in {"dev", "local", "development"}

if is_dev:
    # 允许任意来源（包含 file:// 的 null origin），方便本地直接打开 index.html 调试
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[],
        allow_origin_regex=".*",
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
else:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_parse_cors(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

app.include_router(api_router)

