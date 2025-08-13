import os
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List
import uvicorn
from config import get_llm, get_embeddings
from document_processor import process_pdf_files
from vectorstore import create_vectorstore
from chains import create_conversational_rag_chain
from search import web_search
from langchain_community.chat_message_histories import ChatMessageHistory

app = FastAPI(title="Document Extractor API", description="Chat with PDFs or web content using FastAPI and Groq")

# Pydantic models for request/response
class QueryRequest(BaseModel):
    session_id: str = "default_session"
    question: str

class QueryResponse(BaseModel):
    answer: str
    chat_history: List[dict]

# In-memory session store
session_store = {}

# Dependency to get vectorstore and rag_chain
async def get_rag_chain():
    return session_store.get("rag_chain")

@app.post("/upload_pdf", response_model=dict)
async def upload_pdf(files: List[UploadFile] = File(...)):
    try:
        documents = await process_pdf_files(files)
        embeddings = get_embeddings()
        vectorstore = create_vectorstore(documents, embeddings)
        retriever = vectorstore.as_retriever()
        llm = get_llm()
        rag_chain = create_conversational_rag_chain(llm, retriever, session_store)
        session_store["rag_chain"] = rag_chain
        return {"message": "PDFs processed successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing PDFs: {str(e)}")

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest, rag_chain=Depends(get_rag_chain)):
    try:
        # Initialize session history if not exists
        if request.session_id not in session_store:
            session_store[request.session_id] = ChatMessageHistory()
        session_history = session_store[request.session_id]

        # If no PDFs are uploaded, fall back to web search
        if not rag_chain:
            answer = await web_search(request.question, get_llm(), get_embeddings())
            session_history.add_user_message(request.question)
            session_history.add_ai_message(answer)
            chat_history_dicts = [msg.dict() for msg in session_history.messages]
            return QueryResponse(answer=answer, chat_history=chat_history_dicts)
        
        # If PDFs are uploaded, use the RAG chain
        response = rag_chain.invoke(
            {"input": request.question},
            config={"configurable": {"session_id": request.session_id}}
        )
        answer = response["answer"]
        
        # Fallback to web search if RAG answer is insufficient
        if "I don't know" in answer or not answer.strip():
            answer = await web_search(request.question, get_llm(), get_embeddings())
        
        # Store question and answer in session history
        session_history.add_user_message(request.question)
        session_history.add_ai_message(answer)
        chat_history_dicts = [msg.dict() for msg in session_history.messages]
        
        return QueryResponse(answer=answer, chat_history=chat_history_dicts)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)