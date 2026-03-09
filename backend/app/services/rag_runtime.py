from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from langchain_community.document_loaders import PDFPlumberLoader, PyMuPDFLoader, PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.services.rag_chain import build_rag_chain


def _load_product_docs() -> list:
    pdf_path_candidates = [
        Path.cwd().parent / "product.pdf",  # backend/ 下运行时
        Path.cwd() / "product.pdf",        # 根目录运行时
    ]
    pdf_path = next((p for p in pdf_path_candidates if p.exists()), None)
    if pdf_path is None:
        raise FileNotFoundError(f"未找到 product.pdf，已尝试：{', '.join(str(p) for p in pdf_path_candidates)}")

    docs = None
    for loader_cls in (PDFPlumberLoader, PyMuPDFLoader, PyPDFLoader):
        try:
            docs = loader_cls(str(pdf_path)).load()
            break
        except Exception:
            continue

    if docs is None:
        raise RuntimeError("PDF 无法解析（所有加载器均失败）")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=0)
    return splitter.split_documents(docs)


@lru_cache(maxsize=1)
def get_rag_chain():
    if not settings.deepseek_api_key:
        raise RuntimeError("缺少 DEEPSEEK_API_KEY，请在 backend/.env 中配置。")

    docs = _load_product_docs()
    retriever = BM25Retriever.from_documents(docs)
    retriever.k = settings.rag_top_k

    llm = ChatOpenAI(
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        model=settings.deepseek_chat_model,
        temperature=0.5,
        max_tokens=1024,
    )

    return build_rag_chain(retriever=retriever, llm=llm)

