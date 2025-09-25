import os
import gradio as gr
import glob
from utils.retrieval import VectorStore

from utils.drive import get_drive_service, download_folder
from utils.embedding import Embedder, chunk_text
from utils.retrieval import VectorStore
from utils.llm import load_llama, generate_answer

# ========== Configuration ==========
DRIVE_CREDENTIALS = "service_account.json"
DRIVE_FOLDER_ID = "1Ef8fwgGJMH1biNIyE4-XQZySxN4qM5-7"
LOCAL_DOC_FOLDER = "docs"
MODEL_NAME = "TheBloke/llama-7B-Chat-GGML"  # or another model
INDEX_PATH = "faiss_index.idx"
TEXTS_PATH = "texts.pkl"

# ========== Initialization ==========
def build_index():
    # Download files
    service = get_drive_service(DRIVE_CREDENTIALS)
    download_folder(service, DRIVE_FOLDER_ID, LOCAL_DOC_FOLDER)

    embedder = Embedder()
    vs = None

    # For each file, read text and chunk
    all_chunks = []
    for filepath in glob.glob(os.path.join(LOCAL_DOC_FOLDER, "*")):
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        chunks = chunk_text(text)
        all_chunks.extend(chunks)

    embeddings = embedder.embed_texts(all_chunks)
    vs = VectorStore(dim=embeddings.shape[1])
    vs.add(embeddings, all_chunks)
    vs.save(INDEX_PATH, TEXTS_PATH)
    return vs

def load_index():
    vs = VectorStore.load(INDEX_PATH, TEXTS_PATH)
    return vs

# build or load
if os.path.exists(INDEX_PATH) and os.path.exists(TEXTS_PATH):
    vector_store = load_index()
else:
    vector_store = build_index()

tokenizer, model = load_llama(MODEL_NAME)

def answer_fn(question):
    # Embed question
    embedder = Embedder()
    q_emb = embedder.embed_texts([question])
    # Retrieve top chunks
    hits = vector_store.query(q_emb, top_k=5)
    chunks = [h[0] for h in hits]
    # Generate answer
    resp = generate_answer(tokenizer, model, question, chunks)
    return resp

iface = gr.Interface(fn=answer_fn, inputs="text", outputs="text", title="Doc-based QA Chatbot")

if __name__ == "__main__":
    iface.launch()
