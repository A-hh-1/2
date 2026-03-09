from __future__ import annotations

import os
from pathlib import Path

from langchain_community.vectorstores import Chroma
from langchain_core.retrievers import BaseRetriever
from langchain_community.embeddings import HuggingFaceEmbeddings


def build_chroma_retriever(
    chunks: list[str],
    *,
    persist_directory: str = "./chroma_db",
    collection_name: str = "customer_service_kb",
    k: int = 4,
) -> BaseRetriever:
    """
    接收文本块列表 -> 写入本地 Chroma 向量库（落盘） -> 返回 retriever。

    环境变量依赖（建议写入 backend/.env）：
    - （可选）LOCAL_EMBED_MODEL：如 BAAI/bge-small-zh-v1.5
    """
    if not chunks:
        raise ValueError("chunks 不能为空")

    model_name = os.getenv("LOCAL_EMBED_MODEL", "BAAI/bge-small-zh-v1.5").strip()
    embeddings = HuggingFaceEmbeddings(model_name=model_name)

    persist_path = Path(persist_directory)
    persist_path.mkdir(parents=True, exist_ok=True)

    metadatas = [{"chunk_index": i} for i in range(len(chunks))]

    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        metadatas=metadatas,
        persist_directory=str(persist_path),
        collection_name=collection_name,
    )

    if hasattr(vectorstore, "persist"):
        try:
            vectorstore.persist()
        except Exception:
            pass

    return vectorstore.as_retriever(search_kwargs={"k": k})

