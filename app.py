from dotenv import load_dotenv
import os

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_community.vectorstores import InMemoryVectorStore

import streamlit as st
from time import sleep



# DOCUMENT PROCESSING


def document_process(path):

    # Load PDF
    loader = PyPDFLoader(path)
    docs = loader.load()

    print("Pages:", len(docs))

    # Split documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    docs = splitter.split_documents(docs)

    print("Chunks:", len(docs))

    # Embeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2"
    )

    # Vector database
    vector_db = InMemoryVectorStore.from_documents(
        documents=docs,
        embedding=embeddings
    )

    # Save in session state
    st.session_state.vector_db = vector_db
    st.session_state.document_uploaded = True 
    
# AI MODEL


llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite"
)



# SESSION STATE 

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None



# PDF UPLOADER


if not st.session_state.document_uploaded:

    file = st.file_uploader(
        "Select Your PDF File",
        type="pdf"
    )

    if file is not None:

        with open("uploaded_document.pdf", "wb") as f:
            f.write(file.getvalue())

        with st.spinner("Processing..."):

            document_process("./uploaded_document.pdf")

        st.success("Document Processing Successfully!")

        sleep(1)

        st.rerun()



# CHATBOT


if (
    st.session_state.document_uploaded
    and st.session_state.vector_db is not None
):

    st.subheader(
        "Document Q&A ChatBot - Ask Anything"
    )


    
    # SHOW OLD MESSAGES
    

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])


    
    # CHAT INPUT
    

    query = st.chat_input("Ask Anything...")


    
    # USER QUESTION
    

    if query:

        # Save user message
        st.session_state.messages.append({
            "role": "user",
            "content": query
        })

        # Show user message
        with st.chat_message("user"):
            st.markdown(query)


        
        # SEARCH PDF
        

        documents = (
            st.session_state.vector_db
            .similarity_search(
                query,
                k=2
            )
        )


        
        # CREATE CONTEXT
    

        context = ""

        for doc in documents:
            context += (
                doc.page_content
                + "\n\n"
            )


        
        # PROMPT
    

        prompt = f"""
You are a helpful assistant.

Answer the user's question using ONLY
the information provided in the context.

If the answer is not available in the context,
say:

"I could not find this information in the document."

Context:
{context}

Question:
{query}
"""


        
        # GET AI ANSWER
        

        result = llm.invoke(prompt)


        
        # EXTRACT ANSWER
        

        if isinstance(result.content, list):

            answer = ""

            for item in result.content:

                if isinstance(item, dict):

                    if item.get("type") == "text":
                        answer += item.get("text", "")

                elif isinstance(item, str):

                    answer += item

        else:

            answer = str(result.content)


        
        # SAVE AI MESSAGE
        

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })


        
        # SHOW AI ANSWER
    

        with st.chat_message("assistant"):
            st.markdown(answer)
        


    