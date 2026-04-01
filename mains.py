from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough ,RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

# ✅ Hybrid + Reranking
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank

from langchain_pinecone import Pinecone as PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

import os
from dotenv import load_dotenv
load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# ===============================
# 🔑 CONFIG
# ===============================
apikey = os.environ["GEMINI_API_KEY"]
pineconeapikey = os.environ["PINECONE_API_KEY"]

INDEX_NAME = "hybrid-search-langchain-pinecone"

# ===============================
# 🌐 INIT PINECONE
# ===============================
pc = Pinecone(api_key=pineconeapikey)

if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=1024,  # ✅ FIXED
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(INDEX_NAME)

# ===============================
# 🤖 EMBEDDING + LLM
# ===============================
embedding = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=apikey,
    output_dimensionality=1024
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.1
)

vectorstore = PineconeVectorStore(index=index, embedding=embedding)

# ===============================
# 📚 MEMORY
# ===============================
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# ===============================
# 📄 PROMPT
# ===============================
prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a helpful assistant.

Use chat history to resolve pronouns like he, she, his, her.

Answer ONLY from the context and used history to answer question.
Rules:
- Use bullet points (•) line by line
- Keep concise
- No markdown symbols
-
If not found say:
"I don't have information about that in the uploaded documents."

Context:
{context}
"""),
    ("human", "{question}")
])

# ===============================
# 🔁 QUESTION REWRITE
# ===============================
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """
Rewrite question using chat history to make it standalone.

Example:
"What is his experience?"
→ "What is Sanket's experience?"
"""),
    ("human", "Chat History:\n{chat_history}\n\nQuestion:\n{question}")
])

rewrite_chain = rewrite_prompt | llm | (lambda x: x.content)
# ===============================
# 📤 UPLOAD PDFs
# ===============================
bm25_docs = []   # ✅ store for BM25

@app.post("/upload-pdfs")
async def upload_pdfs(files: list[UploadFile] = File(...)):
    global bm25_docs

    docs = []

    for file in files:
        temp_path = f"temp_{file.filename}"
        with open(temp_path, "wb") as f:
            f.write(await file.read())

        loader = PyPDFLoader(temp_path)
        loaded_docs = loader.load()

        # add metadata
        for d in loaded_docs:
            d.metadata["source"] = file.filename

        docs.extend(loaded_docs)
        os.remove(temp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    splits = splitter.split_documents(docs)

    # ✅ store for hybrid search
    bm25_docs.extend(splits)

    # ✅ vector store
    vectorstore.add_documents(splits)

    return {"message": "PDFs uploaded successfully"}

# ===============================
# 💬 CHAT
# ===============================
@app.post("/chat")
async def chat(query: dict):
    question = query["question"]
    session_id = query.get("session_id", "default")

    # 1. Hybrid + Reranking Retriever
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    bm25_retriever = BM25Retriever.from_documents(bm25_docs)
    bm25_retriever.k = 5

    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.3, 0.7]
    )

    reranker = FlashrankRerank(top_n=3)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=hybrid_retriever
    )

    def format_docs(docs):
        return "\n\n".join([d.page_content for d in docs])

    # 2. RAG Chain
    rag_chain = (
        {
            "context": compression_retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    # 3. Question Rewriter (Contextualize)
    contextualize_chain = rewrite_prompt | llm | (lambda x: x.content.strip())

    # 4. Combine Rewrite + RAG
    def contextualized_rag(inputs):
        """Rewrite question using history, then run RAG"""
        rewritten = contextualize_chain.invoke({
            "chat_history": inputs.get("chat_history", []),
            "question": inputs["question"]
        })
        return rag_chain.invoke(rewritten)

    # 5. Make it a Runnable + Add History
    final_runnable = RunnableLambda(contextualized_rag)

    chain_with_history = RunnableWithMessageHistory(
        final_runnable,
        get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history",
    )

    # Run it
    response = chain_with_history.invoke(
        {"question": question},
        config={"configurable": {"session_id": session_id}}
    )

    return {"answer": response.content}