from langchain_community.vectorstores import Chroma

def create_vectorstore(documents, embeddings):
    return Chroma.from_documents(documents=documents, embedding=embeddings)