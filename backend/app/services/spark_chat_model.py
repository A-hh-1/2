from __future__ import annotations

import base64
import hashlib
import hmac
import json
from datetime import datetime
from time import mktime
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
from wsgiref.handlers import format_date_time

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def _rfc1123_date() -> str:
    cur_time = datetime.utcnow()
    return format_date_time(mktime(cur_time.timetuple()))


def _build_xfyun_auth_url(*, base_url: str, api_key: str, api_secret: str) -> str:
    """
    星火 WebSocket 鉴权 URL（GET + host/date/request-line + authorization）。
    """
    parsed = urlparse(base_url)
    host = parsed.netloc
    path = parsed.path or "/"
    date = _rfc1123_date()

    request_line = f"GET {path} HTTP/1.1"
    tmp = f"host: {host}\n" f"date: {date}\n" f"{request_line}"

    digest = hmac.new(api_secret.encode("utf-8"), tmp.encode("utf-8"), digestmod=hashlib.sha256).digest()
    signature = base64.b64encode(digest).decode("utf-8")
    authorization_origin = (
        f'api_key="{api_key}", algorithm="hmac-sha256", headers="host date request-line", signature="{signature}"'
    )
    authorization = base64.b64encode(authorization_origin.encode("utf-8")).decode("utf-8")

    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query.update({"authorization": authorization, "date": date, "host": host})

    return urlunparse((parsed.scheme, parsed.netloc, parsed.path, parsed.params, urlencode(query), parsed.fragment))


def _to_spark_role(m: BaseMessage) -> str:
    if isinstance(m, SystemMessage):
        return "system"
    if isinstance(m, HumanMessage):
        return "user"
    if isinstance(m, AIMessage):
        return "assistant"
    # 兜底：当作 user
    return "user"


class SparkChatModel(BaseChatModel):
    """
    讯飞星火 WebSocket ChatModel 适配器（用于 LangChain LCEL / RAG 链）。

    环境对应：
    - base_url: 例如 wss://spark-api.xf-yun.com/v4.0/chat
    - domain: 例如 4.0Ultra / generalv3.5 / generalv3 / lite 等（需与 URL 对应）
    """

    model_config = {"extra": "ignore"}

    app_id: str
    api_key: str
    api_secret: str
    base_url: str
    domain: str
    temperature: float = 0.5
    max_tokens: int = 1024
    top_k: int = 4
    uid: str | None = None

    @property
    def _llm_type(self) -> str:  # pragma: no cover
        return "xfyun_spark_ws"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        # 延迟导入，避免不需要时引入 websockets 依赖
        from websockets.sync.client import connect

        auth_url = _build_xfyun_auth_url(base_url=self.base_url, api_key=self.api_key, api_secret=self.api_secret)

        text = [{"role": _to_spark_role(m), "content": m.content} for m in messages]
        payload: dict[str, Any] = {
            "header": {"app_id": self.app_id, **({"uid": self.uid} if self.uid else {})},
            "parameter": {
                "chat": {
                    "domain": self.domain,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                    "top_k": self.top_k,
                }
            },
            "payload": {"message": {"text": text}},
        }

        full = ""
        with connect(auth_url) as ws:
            ws.send(json.dumps(payload, ensure_ascii=False))

            while True:
                raw = ws.recv()
                data = json.loads(raw)

                header = data.get("header") or {}
                if header.get("code", 0) != 0:
                    raise RuntimeError(f"星火调用失败：code={header.get('code')}, message={header.get('message')}")

                choices = (((data.get("payload") or {}).get("choices")) or {})
                texts = choices.get("text") or []
                if texts:
                    full += texts[0].get("content", "")

                # header.status: 0/1/2 (2 为最后一帧)
                if header.get("status") == 2 or choices.get("status") == 2:
                    break

        if stop:
            for s in stop:
                if s and s in full:
                    full = full.split(s)[0]
                    break

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=full))])

