# WebInsight-AI: Complete Project Documentation

> **End-to-End Implementation Guide for the RAG-Powered Web Content Q&A Chatbot**

**Author:** Chidwipak Kuppani  
**Development Period:** April 2025  
**Last Updated:** April 2025

---

## 📌 Repository Note

This project was originally developed on a **remote college computing system** (SSH-based) during my academic work in April 2025. Since it was a research-oriented project, it was stored on the institutional server rather than pushed to GitHub. Now, as I'm preparing for internship applications, I'm pushing all my notable projects to GitHub for portfolio purposes.

---

## 📋 Table of Contents

1. [Project Idea & Motivation](#1-project-idea--motivation)
2. [What We Built](#2-what-we-built)
3. [System Architecture](#3-system-architecture)
4. [Technology Stack Deep-Dive](#4-technology-stack-deep-dive)
5. [Phase-wise Development Journey](#5-phase-wise-development-journey)
6. [Implementation Details](#6-implementation-details)
7. [How RAG Works in This Project](#7-how-rag-works-in-this-project)
8. [Challenges & Solutions](#8-challenges--solutions)
9. [Testing & Validation](#9-testing--validation)
10. [Future Scope](#10-future-scope)
11. [References](#11-references)

---

## 1. Project Idea & Motivation

### The Problem

In the age of information overload, users often need to quickly understand the content of websites without reading through entire pages. Traditional search engines return links, not answers. What if you could simply **ask questions** about any website and get **accurate, contextual answers**?

### The Solution

Build an AI-powered chatbot using **Retrieval-Augmented Generation (RAG)** that:
- Extracts content from any accessible website
- Indexes the content for semantic search
- Allows natural language Q&A about the website
- Provides accurate, source-grounded responses

### Why RAG?

| Approach | Pros | Cons |
|----------|------|------|
| **Pure LLM** | General knowledge | Hallucinations, no source grounding |
| **Pure Search** | Accurate retrieval | No synthesis, raw results |
| **RAG (Our Approach)** | Best of both - accurate + synthesized | Requires pipeline setup |

RAG combines the precision of retrieval systems with the eloquence of generative AI, reducing hallucinations by grounding responses in actual content.

---

## 2. What We Built

### WebInsight-AI Features

```
┌─────────────────────────────────────────────────────────────┐
│                     WebInsight-AI                           │
├─────────────────────────────────────────────────────────────┤
│  ✅ URL Input          - Enter any website URL              │
│  ✅ Content Extraction - BeautifulSoup web scraping         │
│  ✅ Text Chunking      - Smart text segmentation            │
│  ✅ Vector Storage     - FAISS similarity search            │
│  ✅ RAG Pipeline       - LangChain orchestration            │
│  ✅ AI Generation      - Google Gemini responses            │
│  ✅ Chat Interface     - Streamlit web UI                   │
│  ✅ Sample Questions   - Quick exploration starters         │
└─────────────────────────────────────────────────────────────┘
```

### User Flow

```
User enters URL → Content Extracted → Text Chunked → Vectors Created
                                                           ↓
User asks question → Similar chunks retrieved → Augmented prompt sent to LLM
                                                           ↓
                                              AI generates answer ← User sees response
```

---

## 3. System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           FRONTEND LAYER                                │
│                        (Streamlit Web UI)                               │
├─────────────────────────────────────────────────────────────────────────┤
│  URL Input  │  Process Button  │  Chat Interface  │  Sample Questions  │
└──────┬──────────────┬────────────────────┬─────────────────────────────┘
       │              │                    │
       ▼              ▼                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        APPLICATION LAYER                                │
│                          (app.py)                                       │
├─────────────────────────────────────────────────────────────────────────┤
│  Session State Management  │  UI Rendering  │  Event Handling          │
└──────┬──────────────────────────────────────┬───────────────────────────┘
       │                                      │
       ▼                                      ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        UTILITY LAYER                                    │
│                          (utils.py)                                     │
├──────────────────┬──────────────────┬──────────────────┬───────────────┤
│ Content          │ Text             │ Vector           │ RAG           │
│ Extraction       │ Chunking         │ Store            │ Generation    │
│ (BeautifulSoup)  │ (LangChain)      │ (FAISS)          │ (Gemini)      │
└──────────────────┴──────────────────┴──────────────────┴───────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        EXTERNAL SERVICES                                │
├─────────────────────────────────────────────────────────────────────────┤
│  Target Websites (HTTP)            │  Google Gemini API                 │
└────────────────────────────────────┴────────────────────────────────────┘
```

### Data Flow Diagram

```
                    ┌──────────────┐
                    │   Website    │
                    │   (URL)      │
                    └──────┬───────┘
                           │ HTTP GET
                           ▼
                    ┌──────────────┐
                    │   HTML       │
                    │   Content    │
                    └──────┬───────┘
                           │ BeautifulSoup
                           ▼
                    ┌──────────────┐
                    │   Clean      │
                    │   Text       │
                    └──────┬───────┘
                           │ RecursiveCharTextSplitter
                           ▼
                    ┌──────────────┐
                    │   Text       │
                    │   Chunks     │◄─────────────────┐
                    └──────┬───────┘                  │
                           │ Embeddings               │
                           ▼                          │
                    ┌──────────────┐                  │
                    │   FAISS      │                  │
                    │   Index      │──────────────────┘
                    └──────┬───────┘     Similarity Search
                           │
                    ┌──────┴───────┐
                    │   User       │
                    │   Query      │
                    └──────┬───────┘
                           │ Top-K Retrieval
                           ▼
                    ┌──────────────┐
                    │   Context +  │
                    │   Query      │
                    └──────┬───────┘
                           │ Prompt Template
                           ▼
                    ┌──────────────┐
                    │   Google     │
                    │   Gemini     │
                    └──────┬───────┘
                           │ LLM Generation
                           ▼
                    ┌──────────────┐
                    │   Response   │
                    │   to User    │
                    └──────────────┘
```

---

## 4. Technology Stack Deep-Dive

### Frontend: Streamlit

**Why Streamlit?**
- Rapid prototyping for ML/AI applications
- Built-in components for chat interfaces
- Easy session state management
- Hot-reloading for development
- Pure Python - no JavaScript required

**Key Features Used:**
```python
st.set_page_config()      # Page metadata
st.sidebar                # Side navigation
st.chat_input()           # Chat input widget
st.session_state          # Persistent state
st.markdown()             # Custom HTML/CSS injection
```

### LLM: Google Gemini 1.5 Flash

**Why Gemini 1.5 Flash?**
- Fast inference (optimized for speed)
- Large context window (1M tokens)
- Free tier available for development
- Excellent instruction following
- Strong reasoning capabilities

**Configuration:**
```python
llm = ChatGoogleGenerativeAI(
    google_api_key=google_api_key,
    model="gemini-1.5-flash"
)
```

### Vector Store: FAISS

**Why FAISS?**
- Industry-standard from Meta AI
- Efficient similarity search
- No external database required
- CPU-optimized implementation
- Scalable to millions of vectors

**Usage:**
```python
vectorstore = FAISS.from_texts(texts=chunks, embedding=embeddings)
results = vectorstore.similarity_search(query, k=4)
```

### Web Scraping: BeautifulSoup4

**Why BeautifulSoup?**
- Simple, Pythonic API
- Robust HTML parsing
- Handles malformed HTML
- Easy text extraction
- Lightweight (no browser needed)

**Content Extraction Pipeline:**
```python
soup = BeautifulSoup(html, 'html.parser')
# Remove noise
for tag in soup(['script', 'style', 'nav', 'footer']):
    tag.decompose()
# Extract clean text
text = soup.get_text()
```

### RAG Framework: LangChain

**Why LangChain?**
- Modular pipeline components
- Easy LLM integration
- Built-in text splitters
- Standardized interfaces
- Active community

**Components Used:**
- `ChatPromptTemplate` - Prompt engineering
- `RecursiveCharacterTextSplitter` - Text chunking
- `StrOutputParser` - Response parsing

---

## 5. Phase-wise Development Journey

### Phase 1: Research & Planning (Week 1)

**Objectives:**
- Understand RAG architecture
- Research available tools/libraries
- Design system architecture

**Activities:**
- Studied RAG papers and tutorials
- Evaluated LLM options (OpenAI vs Gemini vs local)
- Chose technology stack
- Created project structure

**Outcome:** Clear architecture and tech stack decision

---

### Phase 2: Core Utilities Development (Week 2)

**Objectives:**
- Implement web scraping
- Build text processing pipeline
- Create embedding system

**Key Implementations:**

1. **Content Extraction (`extract_website_content`)**
   ```python
   def extract_website_content(url):
       # HTTP request with browser headers
       # HTML parsing with BeautifulSoup
       # Noise removal (scripts, styles, nav)
       # Text cleaning and normalization
       return cleaned_text
   ```

2. **Text Chunking (`split_text_into_chunks`)**
   ```python
   def split_text_into_chunks(text):
       # Recursive character splitting
       # 1000 char chunks with 100 overlap
       return chunks
   ```

3. **Vector Store (`create_vectorstore`)**
   ```python
   def create_vectorstore(chunks):
       # Generate embeddings
       # Build FAISS index
       return vectorstore
   ```

**Outcome:** Working utility functions

---

### Phase 3: RAG Pipeline Implementation (Week 3)

**Objectives:**
- Integrate Google Gemini
- Build retrieval chain
- Implement response generation

**Key Implementation:**

```python
def generate_rag_response(query, vectorstore):
    # 1. RETRIEVAL: Get relevant chunks
    docs = vectorstore.similarity_search(query, k=4)
    context = "\n".join([doc.page_content for doc in docs])
    
    # 2. AUGMENTATION: Build prompt with context
    prompt = ChatPromptTemplate.from_template(template)
    
    # 3. GENERATION: Get LLM response
    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({"context": context, "question": query})
    
    return response
```

**Outcome:** Functional RAG pipeline

---

### Phase 4: UI Development (Week 3-4)

**Objectives:**
- Create Streamlit interface
- Implement chat UI
- Add styling and UX polish

**Key Features Implemented:**
- URL input with sample suggestions
- Process button with progress feedback
- Chat interface with message bubbles
- Sample questions for quick start
- Custom CSS for brand styling

**Outcome:** Complete user interface

---

### Phase 5: Testing & Polish (Week 4)

**Objectives:**
- Test all components
- Fix edge cases
- Optimize performance

**Testing Done:**
- URL extraction with various websites
- Chunking with different content sizes
- Vector search accuracy
- LLM response quality
- Error handling

**Outcome:** Production-ready application

---

## 6. Implementation Details

### File: `app.py` (Main Application)

**Purpose:** Streamlit web interface

**Key Sections:**

1. **Configuration & Styling (Lines 1-390)**
   - Page config
   - Custom CSS with teal/emerald theme
   - CSS variables for consistency

2. **Session State (Lines 391-407)**
   - Message history
   - Website content
   - Vector store reference
   - Processing state

3. **Sidebar (Lines 408-540)**
   - Sample website buttons
   - URL input field
   - Process button
   - How it works guide

4. **Main Chat Area (Lines 541-647)**
   - Sample questions grid
   - Chat message display
   - User input handling
   - Welcome screen

### File: `utils.py` (Core Utilities)

**Purpose:** RAG pipeline functions

**Functions:**

| Function | Input | Output | Purpose |
|----------|-------|--------|---------|
| `extract_website_content` | URL | Clean text | Web scraping |
| `split_text_into_chunks` | Text | List of chunks | Text segmentation |
| `create_vectorstore` | Chunks | FAISS index | Vector indexing |
| `generate_rag_response` | Query, VectorStore | Response | RAG generation |

**Class: `SimpleEmbeddings`**
- Lightweight embedding generator
- Hash-based deterministic vectors
- No external model dependencies

---

## 7. How RAG Works in This Project

### Step 1: Content Ingestion

```
Website URL → HTTP Request → HTML → BeautifulSoup → Clean Text
                                                         ↓
                                            RecursiveCharacterTextSplitter
                                                         ↓
                                              [Chunk1, Chunk2, ..., ChunkN]
```

### Step 2: Vector Indexing

```
[Chunk1, Chunk2, ..., ChunkN]
           ↓
    SimpleEmbeddings (hash-based)
           ↓
    [Vector1, Vector2, ..., VectorN]  (768-dimensional)
           ↓
       FAISS Index
```

### Step 3: Query Processing

```
User Query: "What is the main topic?"
                 ↓
          SimpleEmbeddings
                 ↓
            Query Vector
                 ↓
    FAISS.similarity_search(k=4)
                 ↓
    [RelevantChunk1, RelevantChunk2, RelevantChunk3, RelevantChunk4]
```

### Step 4: Response Generation

```
Prompt Template:
┌─────────────────────────────────────────┐
│ You are a helpful AI assistant...       │
│                                         │
│ CONTEXT:                                │
│ {retrieved_chunks}                      │
│                                         │
│ USER QUESTION:                          │
│ {user_query}                            │
│                                         │
│ YOUR RESPONSE:                          │
└─────────────────────────────────────────┘
                    ↓
            Google Gemini 1.5 Flash
                    ↓
          Natural language answer
```

---

## 8. Challenges & Solutions

### Challenge 1: Website Content Quality

**Problem:** Many websites have navigation, ads, and other noise mixed with content.

**Solution:** 
- Remove specific HTML tags (script, style, nav, footer, header)
- Use BeautifulSoup's decompose() method
- Apply regex for whitespace normalization

### Challenge 2: Embedding Dependencies

**Problem:** Transformer-based embeddings require large model downloads.

**Solution:**
- Implemented lightweight `SimpleEmbeddings` class
- Hash-based deterministic embeddings
- Trade-off: Less semantic but functional for demo

### Challenge 3: LLM Hallucinations

**Problem:** LLMs can make up information not in the source.

**Solution:**
- Explicit prompt instructions: "Answer based ONLY on context"
- Include "I don't have enough information" fallback
- Limit context to retrieved chunks only

### Challenge 4: Large Website Content

**Problem:** Some websites have massive content exceeding context limits.

**Solution:**
- Text chunking with overlap (1000 chars, 100 overlap)
- Top-k retrieval (only 4 most relevant chunks)
- Focused context prevents token overflow

---

## 9. Testing & Validation

### Test Script: `test_functionality.py`

```bash
python test_functionality.py
```

**Tests Performed:**

| Test | What It Validates |
|------|-------------------|
| API Key Check | Environment configuration |
| Content Extraction | Web scraping works |
| Text Chunking | Splitter creates chunks |
| Vector Store | FAISS index creation |
| Similarity Search | Retrieval functionality |

### Manual Testing Checklist

- [x] Process Wikipedia article
- [x] Process news website
- [x] Ask factual questions
- [x] Ask summary questions
- [x] Test "not found" responses
- [x] Verify chat history persistence
- [x] Check sample questions work
- [x] Validate UI responsiveness

---

## 10. Future Scope

### Short-term Improvements

1. **Better Embeddings**
   - Integrate HuggingFace sentence-transformers
   - Or use Google's embedding API

2. **Multi-website Support**
   - Allow adding multiple URLs
   - Unified vector store

3. **Persistent Storage**
   - Save processed websites
   - Resume sessions

### Long-term Enhancements

1. **Document Support**
   - PDF processing
   - Word documents
   - YouTube transcripts

2. **Advanced RAG**
   - Re-ranking with cross-encoders
   - Query expansion
   - Hybrid search (BM25 + semantic)

3. **Deployment**
   - Streamlit Cloud hosting
   - Docker containerization
   - API endpoint creation

---

## 11. References

### Academic Papers

1. Lewis, P., et al. (2020). "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks." *NeurIPS 2020*.

2. Borgeaud, S., et al. (2022). "Improving Language Models by Retrieving from Trillions of Tokens." *ICML 2022*.

### Documentation

- [LangChain Documentation](https://python.langchain.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [FAISS Documentation](https://faiss.ai/)
- [Google Gemini API](https://ai.google.dev/docs)

### Tutorials & Guides

- LangChain RAG Tutorial
- Streamlit Chat Interface Guide
- BeautifulSoup Web Scraping Docs

---

## 📊 Project Statistics

| Metric | Value |
|--------|-------|
| Total Lines of Code | ~900 |
| Number of Functions | 5 |
| External Dependencies | 10 |
| Development Time | ~4 weeks |
| Files | 6 |

---

**© 2025 Chidwipak Kuppani | WebInsight-AI Project**
