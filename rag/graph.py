import operator
from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END

from rag.prompts import SYSTEM_PROMPT


class RAGState(TypedDict):
    question: str
    retrieved_docs: list[Document]
    answer: str
    chat_history: Annotated[list[dict], operator.add]


def _make_retrieve_node(vector_store):
    def retrieve(state: RAGState) -> dict:
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4},
        )
        docs = retriever.invoke(state["question"])
        return {"retrieved_docs": docs}
    return retrieve


def _make_generate_node(llm):
    def generate(state: RAGState) -> dict:
        context = "\n\n---\n\n".join(doc.page_content for doc in state["retrieved_docs"])
        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        for turn in state["chat_history"]:
            messages.append(HumanMessage(content=turn["human"]))
            messages.append(AIMessage(content=turn["ai"]))
        messages.append(
            HumanMessage(content=f"Context:\n{context}\n\nQuestion: {state['question']}")
        )
        response = llm.invoke(messages)
        return {"answer": response.content}
    return generate


def build_rag_graph(vector_store, llm):
    builder = StateGraph(RAGState)
    builder.add_node("retrieve", _make_retrieve_node(vector_store))
    builder.add_node("generate", _make_generate_node(llm))
    builder.set_entry_point("retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)
    return builder.compile()
