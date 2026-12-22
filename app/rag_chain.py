from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from app.config import CHAT_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL

SYSTEM_PROMPT = """
You are a helpful AI assistant.
Answer the question ONLY using the provided context.
If the answer is not in the context, say "I don't know."
"""

TOP_K = 3


def create_rag_chain(vector_db, return_context: bool = False, retriever=None):
    llm = ChatOpenAI(
        model=CHAT_MODEL,
        base_url=OPENAI_BASE_URL,
        api_key=OPENAI_API_KEY,
        temperature=0
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "Context:\n{context}\n\nQuestion:\n{question}")
        ]
    )

    def rag_answer(question: str):
        if retriever is not None:
            docs = [d for d, _ in retriever.search(question, k=TOP_K)]
        else:
            docs = vector_db.similarity_search(question, k=TOP_K)
        context = "\n\n".join(doc.page_content for doc in docs)

        messages = prompt.format_messages(
            context=context,
            question=question
        )

        answer = llm.invoke(messages).content
        if return_context:
            # dipakai oleh evaluasi RAGAS: butuh jawaban + konteks yang diambil
            return answer, docs
        return answer

    return rag_answer
