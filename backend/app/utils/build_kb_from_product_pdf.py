from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PDFPlumberLoader, PyMuPDFLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.chroma_store import build_chroma_retriever


def _find_product_pdf() -> Path:
    candidates = [
        Path.cwd() / "product.pdf",
        Path.cwd().parent / "product.pdf",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"未找到 product.pdf（已尝试：{', '.join(str(p) for p in candidates)}）")


def build_kb_from_product_pdf() -> None:
    load_dotenv()  # 读取 backend/.env

    pdf_path = _find_product_pdf()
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
    chunks = splitter.split_documents(docs)
    texts = [d.page_content for d in chunks if d.page_content and d.page_content.strip()]

    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    collection = os.getenv("CHROMA_COLLECTION_NAME", "customer_service_kb")

    retriever = build_chroma_retriever(
        texts,
        persist_directory=persist_dir,
        collection_name=collection,
    )

    # 简单验证一次检索可用（不打印内容，避免刷屏）
    _ = retriever.invoke("测试")
    print(f"OK: 已写入 Chroma 本地库。chunks={len(texts)} dir={persist_dir} collection={collection}")


if __name__ == "__main__":
    build_kb_from_product_pdf()

