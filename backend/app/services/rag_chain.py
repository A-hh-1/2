from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnablePassthrough


def _format_docs(docs) -> str:
    return "\n\n".join(getattr(d, "page_content", str(d)) for d in docs)


def build_rag_chain(*, retriever: BaseRetriever, llm) -> Runnable:
    """
    RAG 链：
    - 先检索得到上下文
    - 再以“专业销售顾问”角色，严格根据上下文回答
    - 上下文没有答案就回答“不知道”
    """

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是一名专业销售顾问。\n"
                "你必须只根据【上下文】回答【问题】。\n"
                "如果【上下文】没有足够信息支撑答案，直接回答：不知道。\n"
                "不要编造，不要引入上下文之外的事实。\n"
                "回答请简洁、清晰、可执行。",
            ),
            ("human", "【上下文】\n{context}\n\n【问题】\n{question}"),
        ]
    )

    chain = (
        {
            "context": retriever | _format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain

