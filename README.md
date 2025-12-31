# RAG Chatbot 🇮

Hey there! This is a small side project I built to play around with Retrieval-Augmented Generation (RAG).  
It scrapes the Wikipedia page about India, turns it into a searchable knowledge base, and lets you ask questions that are answered by GPT-4 using only that Wikipedia content. No hallucinations, no outdated facts — just what’s actually on the page.

I made it mostly to learn how RAG works in practice, and it turned out pretty fun to chat with!

## What it does
- Loads the current Wikipedia article on India
- Splits it into chunks and creates vector embeddings
- Stores everything in a local FAISS vector database
- When you ask a question, it finds the most relevant chunks and feeds them to GPT-4
- GPT-4 answers using only those chunks (so the answers stay grounded)

## Quick start

1. **Clone the repo**
   ```bash
   cd india-rag-app

Install dependenciesBashpip install -r requirements.txt
Add your OpenAI key
Copy the example file and fill in your key:Bashcp .env.example .envThen open .env and paste your OpenAI API key.
Run itBashpython app.pyOnce it says the chatbot is ready, just type any question about India!
Type quit or exit when you're done.

Example questions you can try

What countries share a land border with India?
When did India get independence?
What's the population of India?
Tell me about India's major rivers.

Customising it
Want to point it at a different topic? Super easy — just change the URL in app.py:
Pythonloader = WebBaseLoader("https://en.wikipedia.org/wiki/YOUR_TOPIC_HERE")
You could even load a PDF or a folder of text files instead.
Tech stuff (if you're curious)

LangChain (for the whole RAG pipeline)
OpenAI GPT-4 + embeddings
FAISS for the vector store
python-dotenv for keeping keys safe
