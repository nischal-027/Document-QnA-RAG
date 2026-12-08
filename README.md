# Document Q&A – RAG Application

A Document Question Answering application built using **Retrieval-Augmented Generation (RAG)**, LangChain, OpenAI, and Streamlit.

The application allows users to upload PDF documents and ask questions about their contents. Instead of relying entirely on the LLM's internal knowledge, the application retrieves relevant information from the uploaded document and uses it as context to generate answers.

## Features

- Upload PDF documents through a Streamlit interface.
- Extract text from PDFs using PyPDFLoader.
- Split documents into smaller chunks for efficient retrieval.
- Generate embeddings using OpenAI's embedding model.
- Store document embeddings in an in-memory vector database.
- Retrieve relevant document chunks using semantic similarity search.
- Generate context-aware answers using an OpenAI chat model.
- Interactive conversational interface.

## Tech Stack

- Python
- Streamlit
- LangChain
- OpenAI API
- PyPDFLoader
- OpenAI Embeddings (`text-embedding-3-large`)
- Chat Model (`gpt-5-nano`)
- InMemoryVectorStore

## How It Works

The application follows a Retrieval-Augmented Generation (RAG) pipeline:

1. **Document Loading:** The uploaded PDF is processed using PyPDFLoader.
2. **Text Splitting:** RecursiveCharacterTextSplitter divides the document into chunks using a chunk size of 500 and overlap of 100.
3. **Embedding Generation:** OpenAI embeddings convert text chunks into numerical vector representations.
4. **Vector Storage:** The embeddings are stored in an in-memory vector store.
5. **Retrieval:** When a user asks a question, similarity search retrieves the two most relevant chunks.
6. **Augmentation:** Retrieved content is combined with the user's question to form the LLM prompt.
7. **Generation:** The LLM generates an answer based on the retrieved document context.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Document-QnA-RAG.git
cd Document-QnA-RAG
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

Windows:
```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API key

Create a `.env` file in the project directory:

```env
OPENAI_API_KEY=your_openai_api_key
```

### 5. Run the application

```bash
streamlit run app.py
```

## Usage

1. Launch the application.
2. Upload a PDF document.
3. Wait for document processing and embedding generation.
4. Ask questions related to the uploaded document.
5. Receive answers generated using the retrieved document context.

## Future Improvements

- Support multiple document uploads.
- Add persistent vector database storage.
- Improve document retrieval using advanced retrieval techniques.
- Add source citations and page references to generated answers.
- Deploy the application for public access.

## Author

Nischal Acharya

GitHub: https://github.com/nischal-027