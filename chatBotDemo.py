import streamlit as st
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# LangChain Imports
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# -----------------------
# Page config
# -----------------------
st.set_page_config(page_title="C++ RAG Chatbot")
st.title("C++ RAG Chatbot")
st.write("Ask any question related to C++ Introduction")

# -------------------------------
# Cache the vectorstore creation
# -------------------------------
@st.cache_resource
def create_vectorstore(file_path: str):

    # 1. Load the text file
    loader = TextLoader(file_path, encoding="utf-8")
    txt_data = loader.load()

    # 2. Split into chunks
    textsplitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )
    finalDocuments = textsplitter.split_documents(txt_data)

    # 3. Initialize embeddings
    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 4. Create FAISS vector store
    db = FAISS.from_documents(finalDocuments, embedding)

    return db


# 👇 IMPORTANT: give your actual text file name here
vs = create_vectorstore("C++_Introduction.txt")

# -----------------------
# User Query
# -----------------------
query = st.text_input("Enter your question:")

if query:
    results = vs.similarity_search(query, k=10)

    st.write("### Retrieved Results:")
    for i, doc in enumerate(results):
        st.write(f"**Result {i+1}:**")
        st.write(doc.page_content[:300])
        st.write("---")
