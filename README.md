# 🧠 Multi-Mode Groq AI Chatbot

A powerful LLM-powered AI chatbot built using **Streamlit + Groq + LangChain** that supports:

- 💬 Simple Chat
- 📄 PDF-based RAG (Retrieval Augmented Generation)
- 🧠 Conversational RAG with Memory
- 🤖 Agent with Tools (Document Search + Calculator)

This project demonstrates modern **LLM system architecture** including vector databases, embeddings, tool usage, and conversational memory.

---

## 🚀 Features

### 1️⃣ Simple Chat Mode
- Direct conversation with Groq’s LLaMA3 model
- Adjustable temperature control
- Fast inference via Groq API

---

### 2️⃣ PDF RAG Mode
- Upload multiple PDF files
- Automatically:
  - Load documents
  - Split into chunks
  - Generate embeddings
  - Store in FAISS vector database
- Answers questions strictly from document context

---

### 3️⃣ Conversational RAG
- Maintains chat history
- Context-aware follow-up questions
- Uses LangChain message placeholders for memory

---

### 4️⃣ Agent + Tools Mode
Includes:

- 📄 **DocumentSearch Tool** → Searches uploaded PDFs
- 🧮 **Calculator Tool** → Solves math expressions

Uses LangChain ReAct agent architecture to dynamically decide which tool to use.

---

## 🏗️ Architecture Overview

User Input
↓
Streamlit UI
↓
Mode Selection
↓
Simple Chat → LLM
PDF RAG → Retriever → LLM
Conversational RAG → Memory + LLM
Agent Mode → ReAct Agent + Tools
↓
Groq LLaMA3 Model
↓
Response Output


---

## 🛠️ Tech Stack

- **Frontend:** Streamlit
- **LLM:** Groq (LLaMA3-8B-8192)
- **Framework:** LangChain
- **Embeddings:** HuggingFace (all-MiniLM-L6-v2)
- **Vector Store:** FAISS
- **PDF Processing:** PyPDFLoader
- **Environment Management:** python-dotenv

---

## 📦 Installation

### 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/groq-ai-chatbot.git
cd groq-ai-chatbot
2️⃣ Create Virtual Environment
python -m venv venv
Activate environment:

Windows

venv\Scripts\activate
Mac/Linux

source venv/bin/activate
3️⃣ Install Dependencies
pip install -r requirements.txt
If requirements.txt is not available:

pip install streamlit langchain langchain-core langchain-community \
langchain-text-splitters langchain-huggingface langchain-groq \
faiss-cpu sentence-transformers python-dotenv
4️⃣ Setup Environment Variables
Create a .env file in project root:

GROQ_API_KEY=your_groq_api_key_here
5️⃣ Run Application
streamlit run chatbot.py
📂 Project Structure

ChatBot/
│
├── chatbot.py
├── .env
├── requirements.txt
└── README.md

🧠 How RAG Works
Upload PDF

Split into chunks (1000 characters + 200 overlap)

Generate embeddings

Store in FAISS vector database

Retrieve relevant chunks

Pass context to LLM

Generate answer strictly from context

