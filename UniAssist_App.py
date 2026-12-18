import os
import random
import uuid
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="UniAssist Support", layout="centered")

st.markdown("""
    <style>
    [data-testid="stHeader"] { display: none; }
    .stApp { background: linear-gradient(135deg, #e0e7ff 0%, #f3f4f6 100%); }
    [data-testid="stSidebar"] { background-color: #f8fafc; border-right: 1px solid #e2e8f0; }
    [data-testid="stSidebar"] * { color: #1e293b !important; }
    .stMarkdown, p, div[data-testid="stMarkdownContainer"] { color: #0f172a !important; }

    .fancy-title {
        font-family: 'Helvetica Neue', sans-serif;
        color: #1e3a8a !important;
        text-align: center;
        font-weight: 800;
        margin-bottom: 5px;
    }
    .fancy-subtitle {
        text-align: center;
        color: #475569 !important;
        font-size: 1.1em;
        margin-bottom: 30px;
    }

    div.stButton > button:first-child {
        border-radius: 20px;
        border: 2px solid #93c5fd;
        background-color: #ffffff;
        color: #1e40af !important;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    div.stButton > button:first-child:hover {
        border-color: #2563eb;
        background-color: #eff6ff;
        color: #1d4ed8 !important;
        box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.2);
    }

    .stChatMessage {
        background-color: #ffffff !important;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
        padding: 15px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }

    /* Hide default Streamlit avatars */
    [data-testid="chatAvatarIcon-assistant"],
    [data-testid="chatAvatarIcon-user"],
    [data-testid="stChatMessageAvatar"],
    .stChatMessage > div:first-child {
        display: none !important;
        width: 0px !important;
        margin-right: 0px !important;
    }

    /* Keep bottom bar transparent around the input box */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    .stChatInputContainer {
        background: transparent !important;
    }
    [data-testid="stChatInput"] {
        background-color: #262730 !important;
        border: 1px solid #4b4b5b !important;
        border-radius: 15px !important;
    }
    [data-testid="stChatInput"] textarea {
        color: #ffffff !important;
        font-weight: 500 !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #9ca3af !important;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 120px;
    }
    </style>

    <h1 class="fancy-title">UniAssist Support</h1>
    <p class="fancy-subtitle">FAQ Assistant for the University of Debrecen</p>
""", unsafe_allow_html=True)

# Load API key from .env or Streamlit secrets
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY") or st.secrets.get("GOOGLE_API_KEY", None)
if not api_key:
    st.error("Missing GOOGLE_API_KEY. Add it to your .env file or Streamlit secrets.")
    st.stop()
os.environ["GOOGLE_API_KEY"] = api_key

SUGGESTION_POOL = [
    "What are the application deadlines?",
    "How much is the application fee?",
    "Does the university provide accommodation?",
    "Is the medical entrance exam compulsory?",
    "What is a Unipass card?",
    "How do I get health insurance?",
    "How do I submit an application?",
    "What is Neptun?",
    "Do I need a visa to study at UD?",
    "Are there any scholarships available?",
]

# Session state for multiple chats
if "chat_sessions" not in st.session_state:
    initial_id = str(uuid.uuid4())
    st.session_state.chat_sessions = {
        initial_id: {
            "title": "New Chat",
            "messages": [],
            "history_str": "",
            "suggestions": random.sample(SUGGESTION_POOL, 3),
        }
    }
    st.session_state.active_session = initial_id

active_chat = st.session_state.chat_sessions[st.session_state.active_session]

with st.sidebar:
    st.title("Dashboard")
    if st.button("New Chat", use_container_width=True):
        new_id = str(uuid.uuid4())
        st.session_state.chat_sessions[new_id] = {
            "title": f"New Chat {len(st.session_state.chat_sessions) + 1}",
            "messages": [],
            "history_str": "",
            "suggestions": random.sample(SUGGESTION_POOL, 3),
        }
        st.session_state.active_session = new_id
        st.rerun()

    st.divider()
    st.markdown("### Recent Chats")
    for session_id, session_data in st.session_state.chat_sessions.items():
        prefix = "-> " if session_id == st.session_state.active_session else ""
        if st.button(prefix + session_data["title"], key=session_id, use_container_width=True):
            st.session_state.active_session = session_id
            st.rerun()


@st.cache_data
def load_knowledge_base(file_path="knowledge_base.txt"):
    if not os.path.exists(file_path):
        st.error(f"Couldn't find {file_path}")
        st.stop()

    if file_path.lower().endswith(".pdf"):
        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


@st.cache_resource
def get_chain():
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are the UniAssist bot for the University of Debrecen. "
            "Answer questions using ONLY the provided context. "
            "Always reply in the same language the user writes in (e.g., Hungarian, German, Chinese, English), "
            "translating the relevant context if needed. "
            "If the answer isn't in the context, say you don't know in the user's language.\n\n"
            "CONTEXT:\n{context}\n\nHISTORY:\n{history}",
        ),
        ("human", "{question}"),
    ])
    llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0)
    return prompt | llm | StrOutputParser()


qa_context = load_knowledge_base("knowledge_base.txt")
chain = get_chain()
user_query = None

# Render chat history or welcome message
if not active_chat["messages"]:
    with st.chat_message("assistant"):
        st.markdown("### Welcome to UniAssist!")
        st.markdown(
            "I can help with questions about admissions, fees, and campus life at the "
            "**University of Debrecen**. Feel free to ask in any language."
        )
else:
    for msg in active_chat["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# Quick-click suggestion buttons
if active_chat.get("suggestions"):
    st.write("")
    st.markdown("**Suggested Questions:**")
    cols = st.columns(len(active_chat["suggestions"]))
    key_base = f"{st.session_state.active_session}_{len(active_chat['messages'])}"
    for idx, suggestion in enumerate(active_chat["suggestions"]):
        with cols[idx]:
            if st.button(suggestion, key=f"btn{idx}_{key_base}", use_container_width=True):
                user_query = suggestion
    st.write("---")

if chat_box_input := st.chat_input("Ask about admissions, deadlines, or Unideb life..."):
    user_query = chat_box_input

if user_query:
    if not active_chat["messages"]:
        active_chat["title"] = user_query[:20] + "..." if len(user_query) > 20 else user_query

    with st.chat_message("user"):
        st.markdown(user_query)
    active_chat["messages"].append({"role": "user", "content": user_query})

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""
        try:
            for chunk in chain.stream({
                "context": qa_context,
                "question": user_query,
                "history": active_chat["history_str"],
            }):
                full_response += chunk
                placeholder.markdown(full_response + "▌")

            placeholder.markdown(full_response)
            active_chat["messages"].append({"role": "assistant", "content": full_response})
            active_chat["history_str"] += f"User: {user_query}\nAI: {full_response}\n"

            asked = [m["content"] for m in active_chat["messages"] if m["role"] == "user"]
            remaining = [q for q in SUGGESTION_POOL if q not in asked]
            active_chat["suggestions"] = random.sample(remaining, min(3, len(remaining))) if remaining else []
            st.rerun()
        except Exception as e:
            st.error(f"Something went wrong: {e}")