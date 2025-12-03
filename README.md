# Memory-Enhanced RAG Chatbot with LangChain

A Retrieval-Augmented Generation (RAG) chatbot that integrates chat history for context-aware conversations. This implementation uses LangChain, FAISS for vector storage, HuggingFace embeddings, and Groq's LLM.

## Features

- **Document Loading**: Load and process PDF documents using PyMuPDF
- **Smart Chunking**: Split documents into manageable chunks with overlap for context preservation
- **Semantic Search**: Use FAISS vector store with HuggingFace embeddings for efficient retrieval
- **Memory Integration**: Maintain chat history for context-aware conversations
- **Context-Aware Responses**: Reformulate questions based on chat history

## Project Structure

```
src/
├── .env                    # API keys (GROQ_API_KEY, HUGGINGFACEHUB_API_TOKEN)
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── memory_rag_chatbot.py  # Main chatbot implementation (CLI version)
├── rag_chatbot_notebook.ipynb  # Jupyter notebook with interactive UI
└── Dataset/               # Place your PDF files here
    └── (your PDF files)
```

## Prerequisites

- Python 3.8+
- WSL Ubuntu (recommended) or any Linux environment
- Virtual environment (venv)

## Installation

### 1. Clone/Navigate to the project directory

```bash
cd /path/to/Memory-based\ Rag/src
```

### 2. Activate the virtual environment

```bash
# If using the existing venv in parent directory
source ../MemoryRag/bin/activate

# Or create a new venv
python3.8 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

The `.env` file is already configured with the API keys. Make sure it contains:

```
GROQ_API_KEY=your_groq_api_key
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
```

### 5. Add your PDF documents

Place your PDF files in the `Dataset/` folder:

```bash
mkdir -p Dataset
# Copy your PDF files to Dataset/
```

## Usage

### Command Line Interface

```bash
python memory_rag_chatbot.py
```

### Jupyter Notebook (with interactive UI)

```bash
jupyter notebook rag_chatbot_notebook.ipynb
```

## How It Works

### 1. Document Processing
- PDF documents are loaded using PyMuPDFLoader
- Empty pages are filtered out
- Documents are split into chunks (500 chars with 50 char overlap)

### 2. Embedding & Indexing
- Text chunks are converted to embeddings using `sentence-transformers/all-MiniLM-L6-v2`
- Embeddings are indexed in a FAISS vector store for fast similarity search

### 3. Retrieval
- User queries are converted to embeddings
- Top 5 most similar documents are retrieved from the vector store

### 4. Context-Aware Generation
- If chat history exists, the question is reformulated to be standalone
- Retrieved context + reformulated question are sent to Groq LLM
- Response is generated using `deepseek-r1-distill-llama-70b` model

### 5. Memory Management
- Chat history is stored in memory using `InMemoryChatMessageHistory`
- History is used for context-aware question reformulation

## Configuration

### Model Settings

In `memory_rag_chatbot.py`, you can modify:

```python
# LLM Model
model_name = "deepseek-r1-distill-llama-70b"  # or other Groq models

# Embedding Model
embedding_model = "sentence-transformers/all-MiniLM-L6-v2"

# Chunk Settings
chunk_size = 500
chunk_overlap = 50

# Retrieval Settings
k = 5  # Number of documents to retrieve
```

## Example Queries

```
You: What is the main theme of Verity?
Bot: The main theme of "Verity" revolves around...

You: Who murdered Megan Hipwell?
Bot: In "The Girl on the Train", the murderer...

You: What last 2 questions did I ask?
Bot: The last two questions you asked were: 1. "What is the main theme of Verity?" 2. "Who murdered Megan Hipwell?"
```

## Troubleshooting

### Common Issues

1. **ModuleNotFoundError**: Make sure all dependencies are installed
   ```bash
   pip install -r requirements.txt
   ```

2. **API Key Error**: Verify your `.env` file has valid API keys

3. **FAISS Error on ARM**: Use `faiss-cpu` instead of `faiss-gpu`

4. **PDF Loading Error**: Ensure PDF files are valid and not corrupted

## Credits

Based on the article: [Memory-Enhanced RAG Chatbot with LangChain](https://medium.com/@saurabhzodex/memory-enhanced-rag-chatbot-with-langchain-integrating-chat-history-for-context-aware-845100184c4f) by Saurabh Singh

## License

MIT License
