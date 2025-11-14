# langgraph_pdf.py
import os
import numpy as np
import PyPDF2
import re
from langgraph.graph import StateGraph, END

import faiss
from sentence_transformers import SentenceTransformer

from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

from langchain_text_splitters import RecursiveCharacterTextSplitter
import time

# ======================================================
# 1. ENVIRONMENT



# ======================================================
# 2. LOCAL LLM - UPDATED TO LOAD FROM LOCAL FOLDER
# ======================================================
def setup_local_llm():

    model_path = "./tinyllama"
    # env = load_env()
     # env)["MODEL_PATH"]

    print(f"🧠 Loading local LLM from: {model_path}...")

    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        raise FileNotFoundError(f"Model not found at {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,  # Reduced from 512
        temperature=0.3,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        return_full_text=False,  # Don't include the prompt in output
    )
    return HuggingFacePipeline(pipeline=pipe)



# ======================================================
# 3. PDF HANDLING
# ======================================================
def extract_text_from_pdf(pdf_path):
    parts = []
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            parts.append(page.extract_text() or "")
    return "\n".join(parts)


# Function to split text into segments using START/END tags
def split_by_tags(text):
    # Pattern to match content between (START#) and (#END)
    pattern = r'\(START#\)(.*?)\(#END\)'
    segments = re.findall(pattern, text, re.DOTALL)
    # Clean up each segment - remove extra whitespace and fix new lines within text
    cleaned_segments = []
    for segment in segments:
        # Remove new lines between words and clean up whitespace
        cleaned_segment = re.sub(r'\s+', ' ', segment.strip())
        cleaned_segments.append(cleaned_segment)
    return cleaned_segments


# ======================================================
# 4. CUSTOM FAISS RETRIEVER (your technique)
# ======================================================
class CustomFAISSRetriever:
    def __init__(self, segments):
        print("📌 Loading SentenceTransformer embeddings...")
        self.emb_model = SentenceTransformer("all-MiniLM-L6-v2")

        print("📌 Generating embeddings...")
        self.segments = segments
        self.embeddings = self.emb_model.encode(segments)

        print("📌 Building FAISS index...")
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(self.embeddings)

    def invoke(self, query, k=1):
        query_emb = self.emb_model.encode([query])
        distances, indices = self.index.search(np.array(query_emb), k)

        docs = []
        for idx in indices[0]:
            docs.append(self.segments[idx])
        return docs


def setup_pdf_retriever(pdf_text):
    print("📘 Splitting text...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    segments = splitter.split_text(pdf_text)
    return CustomFAISSRetriever(segments)


# ======================================================
# 5. STATE CLASS
# ======================================================
class QAState(dict):
    query: str
    pdf_context: str
    pdf_answer: str


# ======================================================
# 6. GRAPH NODES
# ======================================================
def retrieve_pdf_node(state: QAState, retriever: CustomFAISSRetriever):
    # print("📘 Retrieving from FAISS...")
    docs = retriever.invoke(state["query"], k=1)
    state["pdf_context"] = "\n\n".join(docs)
    print("_____________Context START__________________")
    print(docs)
    print("_____________Context END__________________")
    return state


def extract_answer_only(response: str) -> str:
    """
    Extracts the actual answer text and stops at the next question or irrelevant content
    """
    text = response.strip()

    # Stop at common patterns that indicate new questions or irrelevant content
    stop_patterns = [
        r"Question:.*",
        r"###.*",
        r"Context:.*",
        r"\n\n.*Question",
        r"Next question.*",
        r"Follow-up.*"
    ]

    # Find the earliest stop pattern
    earliest_stop = len(text)
    for pattern in stop_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            earliest_stop = min(earliest_stop, match.start())

    # Cut off everything after the first stop pattern
    if earliest_stop < len(text):
        text = text[:earliest_stop].strip()

    # Original extraction logic
    patterns = [
        r"answer\s*:?",
        r"final\s*answer\s*:?",
        r"response\s*:?",
        r"result\s*:?",
    ]

    lower = text.lower()
    for p in patterns:
        match = re.search(p, lower, flags=re.IGNORECASE)
        if match:
            start = match.end()
            extracted = text[start:].strip()
            if extracted:
                return extracted

    return text


#
# def extract_answer_only(response: str) -> str:
#     """
#     Extracts the actual answer text from an LLM response
#     """
#     text = response.strip()
#
#     patterns = [
#         r"answer\s*:?",
#         r"final\s*answer\s*:?",
#         r"response\s*:?",
#         r"result\s*:?",
#         r"output\s*:?",
#         r"solution\s*:?",
#         r"explanation\s*:?",
#         r"->",
#         r"=>",
#     ]
#
#     lower = text.lower()
#     for p in patterns:
#         match = re.search(p, lower, flags=re.IGNORECASE)
#         if match:
#             start = match.end()
#             extracted = text[start:].strip()
#             if extracted:
#                 return extracted
#
#     lines = text.splitlines()
#     for i, line in enumerate(lines):
#         if line.strip().lower() in ["answer", "final answer", "response", "result"]:
#             if i + 1 < len(lines):
#                 next_line = lines[i + 1].strip()
#                 if next_line:
#                     return next_line
#
#     m = re.search(r":\s*(.+)$", text, flags=re.DOTALL)
#     if m:
#         return m.group(1).strip()
#
#     return text



def answer_from_pdf_node(state: QAState, llm):
    # print("🤖 Generating answer from PDF context...")

    context = state["pdf_context"]

    prompt = (
        f"Use only the following context to answer the question:\n{context}\n\n"
        f"Question: {state['query']}\n"
        f"Answer:"
    )

    start_time = time.time()
    timeout_seconds = 60

    try:
        response = llm.invoke(prompt)

        # Check if we've exceeded timeout during generation
        if time.time() - start_time > timeout_seconds:
            print("⏰ Timeout: Could not generate answer within 1 minute")
            state["pdf_answer"] = "Sorry, I couldn't find the answer in time."
            return state

        clean_answer = extract_answer_only(response)
        print(clean_answer)
        state["pdf_answer"] = clean_answer

    except Exception as e:
        if time.time() - start_time > timeout_seconds:
            print("⏰ Timeout: Could not generate answer within 1 minute")
            state["pdf_answer"] = "Sorry, I couldn't find the answer in time."
        else:
            print(f"Error: {e}")
            state["pdf_answer"] = "Sorry, an error occurred while generating the answer."

    return state

# def answer_from_pdf_node(state: QAState, llm):
#     print("🤖 Generating answer from PDF context...")
#
#     context = state["pdf_context"]
#
#     # Better prompt with clear stopping instructions
#     prompt = (
#         f"Use only the following context to answer the question:\n{context}\n\n"
#         f"Question: {state['query']}\n"
#         f"Answer:"
#     )
#
#     response = llm.invoke(prompt)
#     clean_answer = extract_answer_only(response)
#
#     print(clean_answer)
#     state["pdf_answer"] = clean_answer
#     return state
#
#

# ======================================================
# 7. MAIN EXECUTION
# ======================================================
def main():


    llm = setup_local_llm()

    # env = load_env()
    # extract_text_from_pdf(env["PDF_FILE_PATH"])
    pdf_path = "tourist_spot_bd.pdf"
    pdf_text = extract_text_from_pdf(pdf_path)
    segments = split_by_tags(pdf_text)
    retriever = CustomFAISSRetriever(segments)

    graph = StateGraph(QAState)

    graph.add_node("pdf_retrieval", lambda s: retrieve_pdf_node(s, retriever))
    graph.add_node("pdf_answer", lambda s: answer_from_pdf_node(s, llm))

    graph.set_entry_point("pdf_retrieval")
    graph.add_edge("pdf_retrieval", "pdf_answer")
    graph.add_edge("pdf_answer", END)

    workflow = graph.compile()

    while True:
        query = input("\n🔹 Ask a question (or type 'exit'): ").strip()
        if query.lower() == "exit":
            print("👋 Goodbye!")
            break
        workflow.invoke({"query": query})


if __name__ == "__main__":
    main()