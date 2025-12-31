# A simple Retrieval-Augmented Generation (RAG) app that answers questions about India
# using data scraped from Wikipedia and powered by GPT-4 + LangChain + FAISS

import os
from dotenv import load_dotenv
load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true" 
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "India-RAG-Demo")

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

llm = ChatOpenAI(model="gpt-4", temperature=0.3)

loader = WebBaseLoader("https://en.wikipedia.org/wiki/India")
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
documents = text_splitter.split_documents(docs)
embeddings = OpenAIEmbeddings()
vectorstoredb = FAISS.from_documents(documents, embeddings)


retriever = vectorstoredb.as_retriever(search_kwargs={"k": 4}) 

prompt = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:
<context>
{context}
</context>

Question: {input}
"""
)
document_chain = create_stuff_documents_chain(llm, prompt)

retriever_chain = create_retrieval_chain(retriever, document_chain)

print("\n🇮🇳 India RAG Chatbot is ready! (type 'quit' to exit)\n")

while True:
    question = input("Ask a question about India: ").strip()
    
    if question.lower() in ["quit", "exit", "bye"]:
        print("Goodbye!")
        break
    
    if not question:
        print("Please enter a question.")
        continue
    
    # Invoke the chain
    response = retriever_chain.invoke({"input": question})
    
    print("\nAnswer:")
    print(response["answer"])
    print("\n" + "-"*50 + "\n")