from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

def create_conversational_rag_chain(llm, retriever, session_store):
    contextual_sys_prompt = (
        "Given the chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do Not answer the question, "
        "just reformulate it if needed and otherwise return it as is."
    )
    
    contextual_question_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", contextual_sys_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ]
    )
    
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextual_question_prompt)
    
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer "
        "the question. If you don't know the answer, say that you "
        "don't know. Use three sentences maximum and keep the "
        "answer concise."
        "\n\n"
        "{context}"
    )
    
    question_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ]
    )
    
    qa_chain = create_stuff_documents_chain(llm, question_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)
    
    def get_session_history(session_id: str):
        if session_id not in session_store:
            session_store[session_id] = ChatMessageHistory()
        return session_store[session_id]
    
    return RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )