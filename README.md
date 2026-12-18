# UniAssist

A multilingual FAQ chatbot for the University of Debrecen built with Streamlit, LangChain, and Google Gemini. It answers questions about admissions, deadlines, tuition, visas, accommodation, and academic systems directly from a local knowledge base (`knowledge_base.txt` or PDF) and replies in whatever language the user writes in.

## Features
- **Grounded Q&A (RAG):** Answers strictly from the provided context to avoid hallucinations.
- **Multilingual support:** Automatically detects the user's language (English, Hungarian, German, Chinese, etc.) and responds in the same language.
- **Multi-session chat:** Persistent chat history in the sidebar with quick-switch support and dynamic follow-up question suggestions.
- **Flexible ingestion:** Reads from plain text (`.txt`) or PDF files via `pypdf`.

## Setup
1. Clone the repo and install dependencies:
   ```bash
   git clone [https://github.com/marwan-elhadka/UniAssist.git](https://github.com/marwan-elhadka/UniAssist.git)
   cd UniAssist
   pip install -r requirements.txt
