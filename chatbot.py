import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
import sympy as sp

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents.stuff import create_stuff_documents_chain

from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import Tool
from langchain_core.prompts import PromptTemplate

# -------------------------------------------------
# ENV
# -------------------------------------------------
# Locally this reads a .env file. On Streamlit Community Cloud there is no
# .env file, so we fall back to st.secrets (set in the app's "Secrets" panel).
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY", None)

# -------------------------------------------------
# STREAMLIT UI
# -------------------------------------------------
st.set_page_config(page_title="Groq AI Chatbot", layout="wide")
st.title("🧠 Multi-Mode Groq AI Chatbot")

mode = st.sidebar.selectbox(
    "Select Mode",
    ["Simple Chat", "PDF RAG", "Conversational RAG", "Agent + Tools"]
)

temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.3)

# -------------------------------------------------
# LLM
# -------------------------------------------------
# NOTE: "llama3-8b-8192" has been decommissioned by Groq and will 400 on
# every call. openai/gpt-oss-20b is the current fast/cheap replacement and
# has good tool-use support (needed for Agent + Tools mode).
# Temperature is passed in as an argument so the cache key changes (and the
# LLM is rebuilt) whenever the slider moves - previously the slider had no
# effect after the first run because get_llm() ignored its own cache key.
@st.cache_resource
def get_llm(temp: float):
    return ChatGroq(
        model="openai/gpt-oss-20b",
        groq_api_key=GROQ_API_KEY,
        temperature=temp
    )

llm = get_llm(temperature)

# -------------------------------------------------
# EMBEDDINGS
# -------------------------------------------------
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

embeddings = get_embeddings()

# -------------------------------------------------
# SIMPLE CHAT
# -------------------------------------------------
# Not cached: st.cache_data would key only on `question`, so changing the
# temperature slider (which affects `llm` via closure) silently kept
# returning the old cached answer.
def simple_chat(question):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful AI assistant."),
        ("human", "{input}")
    ])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"input": question})

# -------------------------------------------------
# PDF PROCESSING (Cached)
# -------------------------------------------------
# st.cache_resource, not st.cache_data: the return value is a FAISS
# retriever (holds a live index, not plain serializable data). cache_data
# tries to pickle the return value on every call, which is slow and can
# error out on objects like this.
#
# Writing to the current working directory can also fail on Streamlit
# Community Cloud (read-only in places) - write into the OS temp dir instead.
@st.cache_resource(show_spinner=False)
def process_pdfs(uploaded_files):
    docs = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for file in uploaded_files:
            temp_path = os.path.join(tmp_dir, file.name)
            with open(temp_path, "wb") as f:
                f.write(file.getvalue())
            loader = PyPDFLoader(temp_path)
            docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    splits = splitter.split_documents(docs)
    vectorstore = FAISS.from_documents(splits, embeddings)
    return vectorstore.as_retriever()

# -------------------------------------------------
# PDF RAG
# -------------------------------------------------
def pdf_rag(question, retriever):
    prompt = ChatPromptTemplate.from_template("""
Answer ONLY from the context below.
If the answer is not present, say "I don't know".

<context>
{context}
</context>

Question: {input}
""")
    doc_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, doc_chain)
    result = rag_chain.invoke({"input": question})
    return result["answer"]

# -------------------------------------------------
# CONVERSATIONAL RAG
# -------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

def conversational_rag(question, retriever):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer using the provided context."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])
    doc_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, doc_chain)
    result = rag_chain.invoke({
        "input": question,
        "chat_history": st.session_state.chat_history
    })
    st.session_state.chat_history.append(HumanMessage(content=question))
    st.session_state.chat_history.append(AIMessage(content=result["answer"]))
    return result["answer"]

# -------------------------------------------------
# SAFE CALCULATOR + AGENT TOOLS
# -------------------------------------------------
def safe_calculator(expr: str) -> str:
    """Safely evaluate math expressions using sympy (no code execution risk)."""
    try:
        result = sp.sympify(expr).evalf()
        return str(result)
    except Exception:
        return "Invalid math expression (use numbers/operators only)"

def create_agent_tools(retriever):
    return [
        Tool(
            name="DocumentSearch",
            func=lambda q: "\n".join(
                [d.page_content for d in retriever.invoke(q)]
            ),
            description="Search uploaded PDFs for relevant information"
        ),
        Tool(
            name="Calculator",
            func=safe_calculator,
            description="Solve math expressions like '2+2*(3/4)' or 'sin(pi/2)'"
        )
    ]

@st.cache_resource
def create_react_prompt():
    # Standard ReAct prompt template for better agent performance
    template = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""
    return PromptTemplate.from_template(template)

def create_agent_executor(retriever):
    tools = create_agent_tools(retriever)
    prompt = create_react_prompt()
    agent = create_react_agent(llm, tools, prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True
    )

# -------------------------------------------------
# MAIN
# -------------------------------------------------
if not GROQ_API_KEY:
    st.error("Please set GROQ_API_KEY in .env")
    st.stop()

retriever = None
if mode != "Simple Chat":
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type="pdf",
        accept_multiple_files=True
    )
    if uploaded_files:
        with st.spinner("Processing PDFs..."):
            retriever = process_pdfs(uploaded_files)
        st.success("✅ PDFs processed successfully!")

question = st.text_input("Ask a question:", key="question_input")

if question:
    with st.chat_message("user"):
        st.write(question)
    
    if mode == "Simple Chat":
        with st.chat_message("assistant"):
            response = simple_chat(question)
            st.markdown(response)
    
    elif mode == "PDF RAG" and retriever:
        with st.chat_message("assistant"):
            response = pdf_rag(question, retriever)
            st.markdown(response)
    
    elif mode == "Conversational RAG" and retriever:
        with st.chat_message("assistant"):
            response = conversational_rag(question, retriever)
            st.markdown(response)
    
    elif mode == "Agent + Tools" and retriever:
        if "agent" not in st.session_state:
            with st.spinner("Creating agent..."):
                st.session_state.agent = create_agent_executor(retriever)
        with st.chat_message("assistant"):
            result = st.session_state.agent.invoke({"input": question})
            st.markdown(result["output"])

# Chat history display for Conversational RAG
if mode == "Conversational RAG" and st.session_state.chat_history:
    for msg in st.session_state.chat_history:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.markdown(msg.content)
