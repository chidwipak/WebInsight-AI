# 🌐 WebInsight-AI

> **Chat intelligently with any website using RAG (Retrieval-Augmented Generation) & Google Gemini**

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.31+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-Powered-121212?logo=chainlink&logoColor=white)](https://langchain.com)
[![Google Gemini](https://img.shields.io/badge/Gemini-1.5_Flash-4285F4?logo=google&logoColor=white)](https://ai.google.dev)

---

## 📌 About This Repository

> **Note:** This project was originally developed on a remote college computing system (SSH-based) in **April 2025** for research and learning purposes. All my academic projects were stored on the remote server as they were research-oriented. Now, as I'm applying for internships, I'm pushing these projects to GitHub for portfolio purposes.

**Author:** Chidwipak Kuppani

---

## 🚀 What is WebInsight-AI?

WebInsight-AI is an intelligent chatbot that can **extract content from any website** and **answer questions** about it using the power of:

- **RAG (Retrieval-Augmented Generation)** for accurate, context-aware responses
- **Google Gemini 1.5 Flash** for fast, high-quality language generation
- **FAISS Vector Store** for efficient semantic similarity search
- **Streamlit** for a beautiful, interactive web interface

### ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🌐 **Universal Web Scraping** | Extract content from any accessible website |
| 🧠 **RAG Pipeline** | Retrieval-Augmented Generation for accurate answers |
| ⚡ **Fast Responses** | Powered by Gemini 1.5 Flash |
| 💬 **Interactive Chat** | Natural conversation with chat history |
| 🎨 **Modern UI** | Clean, responsive Streamlit interface |
| 📊 **Sample Questions** | Quick-start suggestions for exploration |

---

## 🛠️ Tech Stack

```
┌─────────────────────────────────────────────────────────┐
│                    WebInsight-AI                        │
├─────────────────────────────────────────────────────────┤
│  Frontend        │  Streamlit + Custom CSS              │
│  LLM             │  Google Gemini 1.5 Flash             │
│  Vector Store    │  FAISS (Facebook AI Similarity)      │
│  Embeddings      │  Custom Hash-based Embeddings        │
│  RAG Framework   │  LangChain                           │
│  Web Scraping    │  BeautifulSoup4 + Requests           │
│  Environment     │  python-dotenv                       │
└─────────────────────────────────────────────────────────┘
```

---

## 📦 Installation

### Prerequisites
- Python 3.9 or higher
- Google API Key (for Gemini)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/ChidwipakKuppani/WebInsight-AI.git
   cd WebInsight-AI
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API Key**
   
   Create a `.env` file in the project root:
   ```env
   GOOGLE_API_KEY=your_google_api_key_here
   ```

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

5. **Open in browser**
   
   Navigate to `http://localhost:8501`

---

## 🎯 How to Use

1. **Enter a URL** in the sidebar (or select a sample website)
2. **Click "Process Website"** to extract and index content
3. **Ask questions** about the website content in the chat
4. **Get AI-powered answers** based on the website's information

### Example Usage

```
Website: https://en.wikipedia.org/wiki/Machine_Learning
Query: "What are the main types of machine learning?"
Response: "Based on the website content, the main types are:
          1. Supervised Learning
          2. Unsupervised Learning  
          3. Reinforcement Learning..."
```

---

## 🧠 How RAG Works

```
┌───────────────┐     ┌───────────────┐     ┌───────────────┐
│   RETRIEVAL   │ ──▶ │  AUGMENTATION │ ──▶ │  GENERATION   │
│               │     │               │     │               │
│ Find relevant │     │ Inject chunks │     │ LLM generates │
│ text chunks   │     │ into prompt   │     │ response      │
└───────────────┘     └───────────────┘     └───────────────┘
       ▲                                           │
       │                                           ▼
┌──────┴──────┐                           ┌───────────────┐
│   FAISS     │                           │   User gets   │
│Vector Store │                           │   answer      │
└─────────────┘                           └───────────────┘
```

---

## 📁 Project Structure

```
WebInsight-AI/
├── app.py                    # Main Streamlit application
├── utils.py                  # RAG pipeline utilities
├── requirements.txt          # Python dependencies
├── test_functionality.py     # Component tests
├── PROJECT_DOCUMENTATION.md  # Detailed implementation guide
├── .env                      # API keys (not in repo)
├── .gitignore               # Git ignore rules
└── README.md                # This file
```

---

## 🔧 Requirements

```
requests==2.31.0
beautifulsoup4==4.12.2
streamlit==1.31.1
langchain-google-genai==1.0.1
google-generativeai==0.4.1
langchain-core>=0.1.42,<0.2.0
langchain-text-splitters==0.0.1
faiss-cpu==1.12.0
langchain-community==0.0.29
python-dotenv==1.0.1
numpy>=1.20.0
```

---

## 🚀 Future Improvements

- [ ] Support multiple websites simultaneously
- [ ] Add PDF and document support
- [ ] Implement semantic embeddings (HuggingFace)
- [ ] Add conversation memory
- [ ] Deploy to cloud (Streamlit Cloud / Hugging Face Spaces)

---

## ⚠️ Notes

- Ensure your `.env` file contains a valid `GOOGLE_API_KEY`
- Some websites may block scraping - always respect robots.txt
- For better semantic understanding, consider upgrading to transformer-based embeddings

---

## 📄 License

This project is for educational and portfolio purposes.

---

**Made with ❤️ by Chidwipak Kuppani**
