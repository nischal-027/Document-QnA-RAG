from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import InMemoryVectorStore
import streamlit as st
from time import sleep


llm = ChatOpenAI(model = "gpt-5-nano")

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "messages" not in st.session_state:
    st.session_state.messages = []


def document_process(path):
    ## document loading
    loader = PyPDFLoader(path)
    docs = loader.load()

    ## splitting
    splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 100)
    docs = splitter.split_documents(docs)

    ## embedding and stores
    embeddings = OpenAIEmbeddings(model = "text-embedding-3-large")
    vector_db = InMemoryVectorStore.from_documents(documents=docs,embedding=embeddings)

    st.session_state.vector_db = vector_db
    st.session_state.document_uploaded = True



st.subheader("Document Q&A ChatBot - Ask Anything")

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False


#### document upload
if not st.session_state.document_uploaded:
    file = st.file_uploader(label="Select Your PDF File", type="pdf")
    if file:
        with open("uploaded_document.pdf", "wb") as f:
            f.write(file.getvalue()) 

        with st.spinner("Processing..."):
            document_process("./uploaded_document.pdf")

        st.markdown("Document Processed Successfully...")
        sleep(2)
        st.rerun()



#### chat ui

if st.session_state.document_uploaded and st.session_state.vector_db:

    # Render the full chat history (everything inside the loop)
    for oneMessage in st.session_state.messages:
        with st.chat_message(oneMessage["role"]):
            st.markdown(oneMessage["content"])

    query = st.chat_input("Ask Anything...")
    if query:

        st.session_state.messages.append({"role": "user", "content": query})

        with st.chat_message("user"):
            st.markdown(query)

        documents = st.session_state.vector_db.similarity_search(query)
        context = ""

        for doc in documents:
            context += doc.page_content + "\n\n"

        prompt = f"""
            You are a helpful document question-answering assistant.

            Instructions:
            1. Answer the user's question using the provided context.
            2. Only include information relevant to the user's question.
            3. Do not summarize or explain the entire document unless explicitly requested.
            4. If the question is a greeting or casual conversation, respond naturally without mentioning the document.
            5. If the answer is not available in the context, clearly say that the document does not contain the answer.

            Context:
            {context}

            Question:
            {query}
            """
        result = llm.invoke(prompt)

        st.session_state.messages.append({"role": "assistant", "content": result.content})

        with st.chat_message("assistant"):
            st.markdown(result.content)