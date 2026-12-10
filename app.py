#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import json
import time
import hashlib
from pathlib import Path
from typing import List
from collections import Counter

from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import FlashrankRerank
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Disable tokenizer parallelism warning on macOS
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"



# 1. Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

app = Flask(__name__)

# 2. Paths & Constants
DOCUMENTS_PATH = Path("data/raw/hdfc_ergo")
VECTORSTORE_PATH = Path("vectorstore/hdfc_ergo_health")
MANIFEST_PATH = VECTORSTORE_PATH / "file_manifest.json"

VECTORSTORE_PATH.mkdir(parents=True, exist_ok=True)
DOCUMENTS_PATH.mkdir(parents=True, exist_ok=True)

COMPANY_NAME = "HDFC ERGO"
PRODUCT_NAME = "Health Insurance Product"

# 3. Initialize Embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    api_key=GOOGLE_API_KEY
)


def get_file_hash(file_path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r") as f:
            return json.load(f)
    return {}


def save_manifest(manifest: dict):
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=4)


def update_vectorstore():
    manifest = load_manifest()

    if (VECTORSTORE_PATH / "index.faiss").exists() and (VECTORSTORE_PATH / "index.pkl").exists():
        print("Loading existing FAISS vector database...")
        vectorstore = FAISS.load_local(
            str(VECTORSTORE_PATH),
            embeddings,
            allow_dangerous_deserialization=True
        )
    else:
        vectorstore = None
        print("No existing FAISS database found. Creating new one...")

    pdf_files = list(DOCUMENTS_PATH.glob("*.pdf"))
    new_or_updated_files = []

    for file_path in pdf_files:
        current_hash = get_file_hash(file_path)
        if manifest.get(file_path.name) != current_hash:
            new_or_updated_files.append(file_path)

    print(f"New or updated PDFs to process: {len(new_or_updated_files)}")

    for file_path in new_or_updated_files:
        print(f"Processing: {file_path.name}")
        loader = PyPDFLoader(str(file_path))
        documents = loader.load()

        for document in documents:
            document.metadata.update({
                "company": COMPANY_NAME,
                "product": PRODUCT_NAME,
                "document_name": file_path.name,
                "document_type": file_path.stem
            })

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)

        for chunk in chunks:
            chunk.metadata["source"] = file_path.name

        texts = [chunk.page_content for chunk in chunks]
        document_vectors = []
        batch_size = 80

        for start in range(0, len(texts), batch_size):
            end = min(start + batch_size, len(texts))
            batch_texts = texts[start:end]
            batch_vectors = embeddings.embed_documents(batch_texts)
            document_vectors.extend(batch_vectors)

            if end < len(texts):
                print("Waiting 65 seconds for quota reset...")
                time.sleep(65)

        if vectorstore is not None:
            ids_to_delete = [
                doc_id for doc_id, doc in vectorstore.docstore._dict.items()
                if doc.metadata.get("source") == file_path.name
            ]
            if ids_to_delete:
                vectorstore.delete(ids=ids_to_delete)

        text_embeddings = list(zip(texts, document_vectors))

        if vectorstore is None:
            vectorstore = FAISS.from_embeddings(
                text_embeddings=text_embeddings,
                embedding=embeddings,
                metadatas=[chunk.metadata for chunk in chunks]
            )
        else:
            vectorstore.add_embeddings(
                text_embeddings=text_embeddings,
                metadatas=[chunk.metadata for chunk in chunks]
            )

        manifest[file_path.name] = get_file_hash(file_path)
        vectorstore.save_local(str(VECTORSTORE_PATH))
        save_manifest(manifest)
        print(f"Saved {file_path.name} to FAISS.")

    return vectorstore


def build_reranking_retriever(vectorstore):
    all_splits = list(vectorstore.docstore._dict.values())
    if not all_splits:
        raise ValueError("No documents found in FAISS vectorstore.")

    semantic_retriever = vectorstore.as_retriever(search_kwargs={"k": 8})
    keyword_retriever = BM25Retriever.from_documents(all_splits, k=8)

    ensemble_retriever = EnsembleRetriever(
        retrievers=[semantic_retriever, keyword_retriever],
        weights=[0.5, 0.5]
    )

    FlashrankRerank.model_rebuild()
    compressor = FlashrankRerank(
        model="ms-marco-TinyBERT-L-2-v2",
        top_n=4
    )

    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=ensemble_retriever
    )


# 4. Structured Output & Groq LLM Setup
class RAGResponse(BaseModel):
    answer: str = Field(
        description="Answer based ONLY on the provided context."
    )
    citations: List[str] = Field(
        description="Exact source filenames and page numbers used (e.g., 'policy.pdf (Page 2)')."
    )
    is_answered_from_context: bool = Field(
        description="True ONLY if the context explicitly contains the answer; False otherwise."
    )


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=GROQ_API_KEY
)
structured_llm = llm.with_structured_output(RAGResponse)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a Health Insurance Policy Assistant.

        Answer the user's question using ONLY the policy context provided.
        
        Instructions:
        1. Do not make up policy details.
        2. If the answer is not available in the context, set is_answered_from_context to False and clearly say:
           "The provided policy documents do not contain sufficient information to answer this question."
        3. Explain the answer in simple language.
        4. Cite the exact Source filename and Page number in the citations list wherever available.
        5. Do not provide medical advice or make claim approval decisions."""
    ),
    (
        "human",
        """Policy Context:
        {context}
        
        User Question:
        {question}"""
    ),
])

generation_chain = prompt | structured_llm


def validate_rag_response(response: RAGResponse, retrieved_docs: list) -> dict:
    if not response.is_answered_from_context or not response.citations:
        return {
            "valid": False,
            "final_answer": "The provided documents do not contain enough information to answer this.",
            "citations": [],
        }

    real_filenames = {
        os.path.basename(str(doc.metadata.get("source", "")))
        for doc in retrieved_docs
    }

    citation_is_real = any(
        any(real_file and real_file in cited for real_file in real_filenames)
        for cited in response.citations
    )

    if not citation_is_real:
        return {
            "valid": False,
            "final_answer": "Response blocked: cited source did not match retrieved documents.",
            "citations": [],
        }

    return {
        "valid": True,
        "final_answer": response.answer,
        "citations": response.citations,
    }


# 5. Initialize Vectorstore & Retriever Once at Server Startup
print("Initializing RAG pipeline...")
vectorstore = update_vectorstore()
reranking_retriever = build_reranking_retriever(vectorstore)
print("RAG pipeline ready!")


def insurance_rag(query: str) -> dict:
    results = reranking_retriever.invoke(query)

    context = "\n\n".join([
        f"Source: {doc.metadata.get('document_name')}, "
        f"Page: {doc.metadata.get('page')}\n"
        f"Content: {doc.page_content}"
        for doc in results
    ])

    groq_output: RAGResponse = generation_chain.invoke({
        "context": context,
        "question": query
    })

    return validate_rag_response(groq_output, results)


# 6. Flask Web Routes
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    query = data.get("query", "").strip()

    if not query:
        return jsonify({"valid": False, "final_answer": "Please enter a question.", "citations": []}), 400

    try:
        result = insurance_rag(query)
        return jsonify(result)
    except Exception as e:
        return jsonify({
            "valid": False,
            "final_answer": f"Server error: {str(e)}",
            "citations": []
        }), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

