"""
Memory-Enhanced RAG Chatbot with LangChain
Integrating Chat History for Context-Aware Conversations

Based on: https://medium.com/@saurabhzodex/memory-enhanced-rag-chatbot-with-langchain-integrating-chat-history-for-context-aware-845100184c4f
"""

# Import Necessary Libraries
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import chain
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


# ============================================
# Configuration
# ============================================

# Load environment variables from .env file
load_dotenv()

# Verify API keys are loaded
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment variables. Please check your .env file.")

# Set HuggingFace token in environment if available
if HUGGINGFACEHUB_API_TOKEN:
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = HUGGINGFACEHUB_API_TOKEN


# ============================================
# Document Loading and Preprocessing
# ============================================

def load_pdf_documents(pdf_paths: list) -> list:
    """
    Load PDF documents from the specified file paths.
    
    Args:
        pdf_paths: List of paths to PDF files
        
    Returns:
        List of Document objects containing page content
    """
    all_pages = []
    for pdf_path in pdf_paths:
        if os.path.exists(pdf_path):
            print(f"Loading: {pdf_path}")
            loader = PyMuPDFLoader(pdf_path)
            pages = loader.load()
            all_pages.extend(pages)
            print(f"  Loaded {len(pages)} pages")
        else:
            print(f"Warning: File not found - {pdf_path}")
    return all_pages


def is_page_empty(page, min_text_length=0):
    """
    Check if a page is empty or contains very little text.
    
    Args:
        page: The page object loaded by PyMuPDFLoader.
        min_text_length: Minimum number of characters to consider a page non-empty.
        
    Returns:
        bool: True if the page is empty, False otherwise.
    """
    return len(page.page_content.strip()) <= min_text_length


def filter_empty_pages(pages: list, min_text_length: int = 0) -> list:
    """
    Filter out empty or nearly empty pages from the document list.
    
    Args:
        pages: List of page objects
        min_text_length: Minimum text length to consider a page valid
        
    Returns:
        Filtered list of pages
    """
    filtered = [page for page in pages if not is_page_empty(page, min_text_length)]
    print(f"Filtered {len(pages) - len(filtered)} empty pages. Remaining: {len(filtered)} pages")
    return filtered


def split_documents(documents: list, chunk_size: int = 500, chunk_overlap: int = 50) -> list:
    """
    Split documents into smaller chunks for processing.
    
    Args:
        documents: List of document objects
        chunk_size: Maximum size of each chunk
        chunk_overlap: Overlap between adjacent chunks
        
    Returns:
        List of text chunks
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    texts = text_splitter.split_documents(documents)
    print(f"Split into {len(texts)} chunks")
    return texts


# ============================================
# Embedding and Vector Store
# ============================================

def create_embeddings(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """
    Initialize HuggingFace embeddings model.
    
    Args:
        model_name: Name of the HuggingFace model to use
        
    Returns:
        HuggingFaceEmbeddings object
    """
    print(f"Loading embedding model: {model_name}")
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    return embeddings


def create_vector_store(texts: list, embeddings) -> FAISS:
    """
    Create a FAISS vector store from text chunks.
    
    Args:
        texts: List of text chunks
        embeddings: Embeddings model
        
    Returns:
        FAISS vector store
    """
    print("Creating FAISS vector store...")
    vectorstore = FAISS.from_documents(texts, embeddings)
    print("Vector store created successfully")
    return vectorstore


# ============================================
# Retrieval
# ============================================

def create_retriever(vectorstore: FAISS, k: int = 5):
    """
    Create a retriever from the vector store.
    
    Args:
        vectorstore: FAISS vector store
        k: Number of documents to retrieve
        
    Returns:
        Retriever object
    """
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
    return retriever


# ============================================
# Generation with Memory
# ============================================

def get_msg_content(msg):
    """Extract content from a message object."""
    return msg.content


def create_rag_chain(retriever, chatgroq_api_key: str, model_name: str = "llama-3.3-70b-versatile"):
    """
    Create the RAG chain with memory integration.
    
    Args:
        retriever: Document retriever
        chatgroq_api_key: Groq API key
        model_name: Name of the Groq model to use
        
    Returns:
        Tuple of (qa_with_history, chat_history_for_chain)
    """
    # Initialize the ChatGroq Model
    print(f"Initializing ChatGroq model: {model_name}")
    chatgroq_model = ChatGroq(
        temperature=0,
        model_name=model_name,
        api_key=chatgroq_api_key
    )
    
    # Contextualize System Prompt - for reformulating questions
    contextualize_system_prompt = (
        """Given a chat history and the latest user question \
which might reference context in the chat history, formulate a standalone question \
which can be understood without the chat history. Do NOT answer the question, \
just reformulate it if needed and otherwise return it as is."""
    )
    
    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_system_prompt),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
    ])
    
    # Create the contextualize chain
    contextualize_chain = (
        contextualize_prompt
        | chatgroq_model
        | get_msg_content
    )
    
    # Question-Answering System Prompt
    qa_system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context mentioned within delimiter ### to answer "
        "the question. If you don't know the answer, say that you "
        "Sorry, I don't know."
        "\n\n"
        "###"
        "{context}"
        "###"
    )
    
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
    ])
    
    # Create the QA chain
    qa_chain = (
        qa_prompt
        | chatgroq_model
        | get_msg_content
    )
    
    # Define the overall chain that uses both retrieved documents and chat history
    @chain
    def history_aware_qa(input):
        # Rephrase the question if needed
        if input.get('chat_history'):
            question = contextualize_chain.invoke(input)
        else:
            question = input['input']
        
        # Get context from the retriever
        context = retriever.invoke(question)
        
        # Get the final answer
        return qa_chain.invoke({
            **input,
            "context": context
        })
    
    # Incorporate Chat History
    chat_history_for_chain = InMemoryChatMessageHistory()
    
    qa_with_history = RunnableWithMessageHistory(
        history_aware_qa,
        lambda _: chat_history_for_chain,
        input_messages_key="input",
        history_messages_key="chat_history",
    )
    
    return qa_with_history, chat_history_for_chain


# ============================================
# Chatbot Response Function
# ============================================

def chatbot_response(qa_with_history, user_input: str, session_id: str = "123") -> str:
    """
    Generate a response from the chatbot.
    
    Args:
        qa_with_history: The RAG chain with history
        user_input: User's question
        session_id: Session identifier for chat history
        
    Returns:
        Chatbot's response string
    """
    result = qa_with_history.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": session_id}},
    )
    return result


def clean_response(response: str) -> str:
    """
    Clean the response by removing <think> tags if present.
    
    Args:
        response: Raw response from the model
        
    Returns:
        Cleaned response string
    """
    # Remove <think>...</think> content if present
    if '<think>' in response and '</think>' in response:
        think_start = response.find('<think>')
        think_end = response.find('</think>') + len('</think>')
        response = response[:think_start] + response[think_end:]
    return response.strip()


# ============================================
# Main Application
# ============================================

def main():
    """Main function to run the Memory-Enhanced RAG Chatbot."""
    
    print("=" * 60)
    print("Memory-Enhanced RAG Chatbot with LangChain")
    print("=" * 60)
    print()
    
    # Get PDF files from Dataset folder
    dataset_path = "./Dataset"
    
    # Check if Dataset folder exists
    if not os.path.exists(dataset_path):
        os.makedirs(dataset_path)
        print(f"Created Dataset folder at: {dataset_path}")
        print("Please add your PDF files to the Dataset folder and restart.")
        print()
        print("Example:")
        print("  ./Dataset/your-document.pdf")
        return
    
    # Find all PDF files in the Dataset folder
    pdf_files = [
        os.path.join(dataset_path, f) 
        for f in os.listdir(dataset_path) 
        if f.lower().endswith('.pdf')
    ]
    
    if not pdf_files:
        print("No PDF files found in the Dataset folder.")
        print("Please add PDF files to: ./Dataset/")
        return
    
    print(f"Found {len(pdf_files)} PDF file(s)")
    
    # Step 1: Load and preprocess documents
    print("\n[1/5] Loading documents...")
    all_pages = load_pdf_documents(pdf_files)
    
    if not all_pages:
        print("No pages loaded. Please check your PDF files.")
        return
    
    # Step 2: Filter empty pages
    print("\n[2/5] Filtering empty pages...")
    filtered_pages = filter_empty_pages(all_pages)
    
    # Step 3: Split documents into chunks
    print("\n[3/5] Splitting documents...")
    texts = split_documents(filtered_pages)
    
    # Step 4: Create embeddings and vector store
    print("\n[4/5] Creating embeddings and vector store...")
    embeddings = create_embeddings()
    vectorstore = create_vector_store(texts, embeddings)
    
    # Step 5: Create retriever and RAG chain
    print("\n[5/5] Setting up RAG chain with memory...")
    retriever = create_retriever(vectorstore, k=5)
    qa_with_history, chat_history = create_rag_chain(retriever, GROQ_API_KEY)
    
    print("\n" + "=" * 60)
    print("Chatbot is ready! Type 'quit' or 'exit' to stop.")
    print("=" * 60)
    print()
    
    # Interactive chat loop
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            # Get response
            response = chatbot_response(qa_with_history, user_input)
            cleaned_response = clean_response(response)
            
            print(f"\nBot: {cleaned_response}\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {str(e)}\n")


if __name__ == "__main__":
    main()
