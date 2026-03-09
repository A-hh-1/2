from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import PDFPlumberLoader, PyMuPDFLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def print_product_pdf_first_two_chunks() -> None:
    pdf_path = Path.cwd() / "product.pdf"
    if not pdf_path.exists():
        raise FileNotFoundError(f"未找到文件：{pdf_path}")

    docs = None
    for loader_cls in (PDFPlumberLoader, PyMuPDFLoader, PyPDFLoader):
        try:
            docs = loader_cls(str(pdf_path)).load()
            break
        except Exception:
            continue

    if docs is None:
        print("PDF 无法解析（所有加载器均失败）。")
        return
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=0)
    chunks = splitter.split_documents(docs)

    if not chunks:
        print("PDF 内容为空或无法解析。")
        return

    for i, d in enumerate(chunks[:2], start=1):
        print(f"\n===== Chunk {i} / {min(2, len(chunks))} =====")
        print(d.page_content)


if __name__ == "__main__":
    print_product_pdf_first_two_chunks()

