import os
from fastapi import UploadFile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

async def process_pdf_files(files: list[UploadFile]):
    documents = []
    for file in files:
        temp_pdf = f"./temp_{file.filename}"
        with open(temp_pdf, 'wb') as f:
            f.write(await file.read())
        loader = PyPDFLoader(temp_pdf)
        docs = loader.load()
        documents.extend(docs)
        if os.path.exists(temp_pdf):
            os.remove(temp_pdf)
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    splits = text_splitter.split_documents(documents)
    return splits
