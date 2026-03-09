from __future__ import annotations

import base64
import hashlib
import hmac
import json
import struct
from datetime import datetime
from time import mktime
from typing import Iterable
from urllib.parse import urlencode, urlparse, urlunparse, parse_qsl
from wsgiref.handlers import format_date_time

import httpx
from langchain_core.embeddings import Embeddings


def _rfc1123_date() -> str:
    cur_time = datetime.utcnow()
    return format_date_time(mktime(cur_time.timetuple()))


def _build_xfyun_auth_url(*, base_url: str, method: str, api_key: str, api_secret: str) -> str:
    """
    根据讯飞通用签名机制生成带鉴权参数的最终 URL。
    参考：通用URL鉴权文档（host/date/request-line/authorization）。
    """
    parsed = urlparse(base_url)
    host = parsed.netloc
    path = parsed.path or "/"
    date = _rfc1123_date()

    request_line = f"{method.upper()} {path} HTTP/1.1"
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


def _decode_feature_vector_base64(feature_text: str) -> list[float]:
    raw = base64.b64decode(feature_text)
    if len(raw) % 4 != 0:
        raise ValueError("向量字节长度不合法（非 4 的倍数）")
    count = len(raw) // 4
    return list(struct.unpack("<" + "f" * count, raw))


def _make_payload_text(content: str) -> str:
    msg = {"messages": [{"content": content, "role": "user"}]}
    return base64.b64encode(json.dumps(msg, ensure_ascii=False).encode("utf-8")).decode("utf-8")


class SparkEmbeddings(Embeddings):
    """
    讯飞星火 Embeddings（Embeddingp / Embeddingq）适配器。

    - embed_documents(): 默认走 Embeddingp（文档向量化，domain=para）
    - embed_query(): 默认走 Embeddingq（问题向量化，domain=query）
    """

    def __init__(
        self,
        *,
        app_id: str,
        api_key: str,
        api_secret: str,
        embeddingp_url: str,
        embeddingq_url: str,
        timeout_s: float = 30.0,
        uid: str | None = None,
        doc_domain: str = "para",
        query_domain: str = "query",
    ) -> None:
        self.app_id = app_id
        self.api_key = api_key
        self.api_secret = api_secret
        self.embeddingp_url = embeddingp_url
        self.embeddingq_url = embeddingq_url
        self.timeout_s = timeout_s
        self.uid = uid
        self.doc_domain = doc_domain
        self.query_domain = query_domain

    def _embed(self, *, texts: Iterable[str], base_url: str, domain: str) -> list[list[float]]:
        url = _build_xfyun_auth_url(base_url=base_url, method="POST", api_key=self.api_key, api_secret=self.api_secret)
        out: list[list[float]] = []

        with httpx.Client(timeout=self.timeout_s) as client:
            for t in texts:
                body = {
                    "header": {"app_id": self.app_id, "status": 3, **({"uid": self.uid} if self.uid else {})},
                    "parameter": {
                        "emb": {
                            "domain": domain,
                            "feature": {
                                "encoding": "utf8",
                                "compress": "raw",
                                "format": "plain",
                            },
                        }
                    },
                    "payload": {
                        "messages": {
                            "encoding": "utf8",
                            "compress": "raw",
                            "format": "json",
                            "status": 3,
                            "text": _make_payload_text(t),
                        }
                    },
                }
                resp = client.post(url, json=body)
                resp.raise_for_status()
                data = resp.json()

                header = data.get("header") or {}
                code = header.get("code", -1)
                if code != 0:
                    raise RuntimeError(f"星火 Embeddings 调用失败：code={code}, message={header.get('message')}")

                feature = (((data.get("payload") or {}).get("feature")) or {})
                feature_text = feature.get("text")
                if not feature_text:
                    raise RuntimeError("星火 Embeddings 响应缺少 payload.feature.text")

                out.append(_decode_feature_vector_base64(feature_text))

        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts=texts, base_url=self.embeddingp_url, domain=self.doc_domain)

    def embed_query(self, text: str) -> list[float]:
        return self._embed(texts=[text], base_url=self.embeddingq_url, domain=self.query_domain)[0]

