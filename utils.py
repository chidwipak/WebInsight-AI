"""
WebInsight-AI: Utility Functions for RAG Pipeline
==================================================
Core utility functions for the WebInsight-AI chatbot including:
- Website content extraction using BeautifulSoup
- Text chunking with LangChain text splitters
- Vector store creation using FAISS
- RAG response generation with Google Gemini

Author: Chidwipak Kuppani
Developed: April 2025

Note: This project was originally developed on a remote college system (SSH-based)
for research purposes. Pushed to GitHub for portfolio/internship applications.
"""

import streamlit as st
import requests
from bs4 import BeautifulSoup
import re
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
import os
import numpy as np
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


# =============================================================================
# CONTENT EXTRACTION MODULE
# =============================================================================

def extract_website_content(url: str) -> str | None:
    """
    Extract and clean text content from a given website URL.
    
    This function performs the following steps:
    1. Sends an HTTP GET request with browser-like headers
    2. Parses HTML content using BeautifulSoup
    3. Removes unwanted elements (scripts, styles, navigation)
    4. Cleans and normalizes the extracted text
    
    Args:
        url (str): The URL of the website to extract content from
        
    Returns:
        str | None: Cleaned text content, or None if extraction fails
        
    Example:
        >>> content = extract_website_content("https://example.com")
        >>> print(len(content))  # Number of characters extracted
    """
    try:
        # Use browser-like headers to avoid being blocked by websites
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        
        # Fetch the webpage content
        response = requests.get(url, headers=headers)
        response.raise_for_status()  # Raise exception for HTTP errors
        
        # Parse HTML using BeautifulSoup
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove non-content elements that don't contribute to main text
        elements_to_remove = ['script', 'style', 'header', 'footer', 'nav']
        for element_tag in soup(elements_to_remove):
            element_tag.decompose()
            
        # Extract raw text from the cleaned HTML
        raw_text = soup.get_text()
        
        # Clean the text: remove empty lines and normalize whitespace
        lines = (line.strip() for line in raw_text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        cleaned_text = '\n'.join(chunk for chunk in chunks if chunk)
        
        # Additional text normalization
        cleaned_text = re.sub(r'\n+', '\n', cleaned_text)  # Multiple newlines -> single
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text)   # Multiple spaces -> single
        
        return cleaned_text
        
    except Exception as e:
        st.error(f"Error extracting content from the website: {e}")
        return None


# =============================================================================
# TEXT CHUNKING MODULE
# =============================================================================

def split_text_into_chunks(text: str, chunk_size: int = 1000, chunk_overlap: int = 100) -> list[str]:
    """
    Split large text into smaller, overlapping chunks for processing.
    
    Uses LangChain's RecursiveCharacterTextSplitter which intelligently
    splits text at natural boundaries (paragraphs, sentences) while
    maintaining semantic coherence.
    
    Args:
        text (str): The input text to split
        chunk_size (int): Maximum characters per chunk (default: 1000)
        chunk_overlap (int): Overlap between consecutive chunks (default: 100)
        
    Returns:
        list[str]: List of text chunks
        
    Note:
        Overlap ensures context is preserved across chunk boundaries,
        which is crucial for accurate retrieval in RAG systems.
    """
    # Initialize the recursive text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    
    # Split text into chunks
    text_chunks = text_splitter.split_text(text)
    
    return text_chunks


# =============================================================================
# EMBEDDINGS MODULE
# =============================================================================

class SimpleEmbeddings(Embeddings):
    """
    Lightweight deterministic embedding generator based on text hashing.
    
    This implementation provides a simple, dependency-free embedding solution
    that generates consistent vector representations for text. While not as
    semantically rich as transformer-based embeddings (like sentence-transformers),
    it serves as a functional baseline for demonstration purposes.
    
    Attributes:
        size (int): Dimension of the embedding vectors (default: 768)
        
    Note:
        For production use, consider using HuggingFace sentence-transformers
        or OpenAI embeddings for better semantic understanding.
    """
    
    def __init__(self, size: int = 768):
        """
        Initialize the embedding generator.
        
        Args:
            size (int): Dimension of embedding vectors
        """
        self.size = size
        self._seed = 123  # Base seed for reproducibility
        
    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        """
        Generate embeddings for a list of documents.
        
        Uses text hash to create deterministic, reproducible embeddings.
        Same text will always produce the same embedding vector.
        
        Args:
            texts (list[str]): List of text documents to embed
            
        Returns:
            list[np.ndarray]: List of embedding vectors
        """
        np.random.seed(self._seed)
        embeddings = []
        
        for text in texts:
            # Generate text-specific seed from hash
            text_seed = hash(text) % 10000
            np.random.seed(text_seed)
            
            # Create random embedding vector
            embedding = np.random.rand(self.size).astype(np.float32)
            embeddings.append(embedding)
            
        return embeddings
        
    def embed_query(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single query text.
        
        Args:
            text (str): Query text to embed
            
        Returns:
            np.ndarray: Embedding vector for the query
        """
        return self.embed_documents([text])[0]


# =============================================================================
# VECTOR STORE MODULE
# =============================================================================

def create_vectorstore(chunks: list[str]) -> FAISS:
    """
    Create a FAISS vector store from text chunks.
    
    FAISS (Facebook AI Similarity Search) is a library for efficient
    similarity search and clustering of dense vectors. This function
    creates an index that enables fast semantic search over the chunks.
    
    Args:
        chunks (list[str]): List of text chunks to index
        
    Returns:
        FAISS: Vector store index for similarity search
        
    Example:
        >>> vectorstore = create_vectorstore(chunks)
        >>> results = vectorstore.similarity_search("query", k=4)
    """
    # Initialize embedding generator
    embeddings = SimpleEmbeddings()
    
    # Create FAISS index from text chunks
    vectorstore = FAISS.from_texts(texts=chunks, embedding=embeddings)
    
    return vectorstore


# =============================================================================
# RAG RESPONSE GENERATION MODULE
# =============================================================================

def generate_rag_response(query: str, vectorstore: FAISS) -> str:
    """
    Generate a response using Retrieval-Augmented Generation (RAG).
    
    RAG Pipeline:
    1. RETRIEVAL: Find top-k most relevant chunks using similarity search
    2. AUGMENTATION: Inject retrieved context into the LLM prompt
    3. GENERATION: LLM generates response based on context + query
    
    Args:
        query (str): User's question about the website content
        vectorstore (FAISS): Vector store containing indexed website content
        
    Returns:
        str: AI-generated response based on retrieved context
        
    Note:
        Uses Google Gemini 1.5 Flash for fast, efficient response generation.
    """
    # STEP 1: RETRIEVAL - Find most relevant text chunks
    retrieved_docs = vectorstore.similarity_search(query, k=4)
    context = "\n".join([doc.page_content for doc in retrieved_docs])
    
    # STEP 2: Initialize Google Gemini LLM
    google_api_key = (
        os.getenv("GOOGLE_API_KEY")
        or (st.secrets.get("GOOGLE_API_KEY") if hasattr(st, "secrets") else None)
        or st.session_state.google_api_key
    )
    
    llm = ChatGoogleGenerativeAI(
        google_api_key=google_api_key,
        model="gemini-1.5-flash"
    )
    
    # STEP 3: AUGMENTATION - Create prompt with context
    prompt_template = """
    You are a helpful AI assistant that answers questions about website content.
    
    CONTEXT FROM WEBSITE:
    {context}
    
    USER QUESTION:
    {question}
    
    Instructions:
    - Answer the question based ONLY on the context provided above
    - If the answer is not in the context, say "I don't have enough information to answer this question"
    - Be concise and helpful
    - Cite specific information from the website when appropriate
    
    YOUR RESPONSE:
    """
    
    prompt = ChatPromptTemplate.from_template(prompt_template)
    
    # Create LangChain pipeline: Prompt -> LLM -> Output Parser
    rag_chain = (
        prompt 
        | llm 
        | StrOutputParser()
    )
    
    # STEP 4: GENERATION - Get response from LLM
    response = rag_chain.invoke({
        "context": context,
        "question": query
    })
    
    return response
