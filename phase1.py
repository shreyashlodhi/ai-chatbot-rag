# Phase 1 imports
import streamlit as st

# Phase 2 imports
import os
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# Phase 2 imports
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain.indexes import VectorstoreIndexCreator
from langchain.chains import RetrievalQA

st.title("RAG Chatbot!")

# Setup a session state variable to hold all the old messages
if 'messages' not in st.session_state:
    st.session_state.messages =[]

# Display all the historical messages
for message in st.session_state.messages:
    st.chat_message(message['role']).markdown(message['content'])

@st.cache_resource
def get_vectorstore():
    pdf_name = "./nlp.pdf"
    loaders = [PyPDFLoader(pdf_name)]
    # Create chunks, aka vectors (ChromaDb)
    index = VectorstoreIndexCreator(
        embedding=HuggingFaceEmbeddings(model='all-MiniLM-L12-v2'),
        text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    ).from_loaders(loaders)
    return index.vectorstore

prompt = st.chat_input("Pass your prompt here!")

if prompt:
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({'role':'user','content':prompt})

    groq_sys_prompt = ChatPromptTemplate.from_template("""You are very smart at everything, you always give the best, the most accurate and most precise answers. Answeer the following Question: {user_prompt}. Start the answer directly. No small talk please""")

    model = "llama3-8b-8192"
    groq_chat = ChatGroq(
        groq_api_key = os.environ.get("Enter you Api Key"),
        model_name=model
    )

    try:
        vectorestore= get_vectorstore()
        if vectorestore is None:
            st.error("Failed to load the document")
        
        chain = RetrievalQA.from_chain_type(
            llm=groq_chat,
            chain_type='stuff',
            retriever=vectorestore.as_retriever(search_kwargs=({"k":3})),
            return_source_documents=True
        )
        
        result = chain({"query":prompt})
        response = result["result"]

        # response="I am your Assistant!"
        st.chat_message("assistant").markdown(response)
        st.session_state.messages.append({'role':'user','content':response})
    
    except Exception as e:
        st.error(f"Error: [{str(e)}]")