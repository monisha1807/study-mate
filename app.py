# app.py
import os
import uuid
from pathlib import Path
from dotenv import load_dotenv
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import numpy as np
import requests
from werkzeug.utils import secure_filename

# Load env
load_dotenv()
HF_API_TOKEN = os.getenv("HF_API_TOKEN") or os.getenv("HF_API_TOKEN".upper()) or os.getenv("HF_API_TOKEN")
HF_MODEL = os.getenv("HF_MODEL", "ibm-granite/granite-3.3-2b-instruct")

MODEL_NAME = "all-MiniLM-L6-v2"  # sentence-transformers for embeddings
EMBEDDER = SentenceTransformer(MODEL_NAME)

UPLOAD_FOLDER = Path("uploaded")
UPLOAD_FOLDER.mkdir(exist_ok=True)

app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)

# simple in-memory store
DOCS = {}

# ---------- Utilities ----------
def extract_text_from_pdf(path):
    doc = fitz.open(path)
    pages = []
    for page in doc:
        pages.append(page.get_text("text"))
    doc.close()
    return "\n".join(pages)

def chunk_text(text, chunk_size_words=300, overlap_words=60):
    tokens = text.replace("\r", " ").split()
    chunks = []
    i = 0
    while i < len(tokens):
        chunk = tokens[i:i+chunk_size_words]
        chunks.append(" ".join(chunk))
        i += chunk_size_words - overlap_words
    return chunks

# build faiss index helper
try:
    import faiss
    HAS_FAISS = True
except Exception:
    HAS_FAISS = False
    faiss = None
    from sklearn.neighbors import NearestNeighbors

def build_index(embeddings_np):
    d = int(embeddings_np.shape[1])
    if HAS_FAISS:
        idx = faiss.IndexFlatIP(d)
        faiss.normalize_L2(embeddings_np)
        idx.add(embeddings_np)
        return ("faiss", idx)
    else:
        nn = NearestNeighbors(n_neighbors=5, metric="cosine")
        nn.fit(embeddings_np)
        return ("sklearn", nn)

def search_index(doc_entry, q_emb, top_k=5):
    emb = q_emb.copy()
    if doc_entry["index_type"] == "faiss":
        faiss.normalize_L2(emb)
        D, I = doc_entry["index"].search(emb, top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            results.append((float(score), doc_entry["passages"][int(idx)]))
        return results
    else:
        distances, indices = doc_entry["index"].kneighbors(emb, n_neighbors=top_k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            sim = 1.0 - float(dist)
            results.append((sim, doc_entry["passages"][int(idx)]))
        return results

# ---------- Routes ----------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload_pdf():
    if 'file' not in request.files:
        return jsonify({"error":"no file uploaded"}), 400
    f = request.files['file']
    if f.filename == '':
        return jsonify({"error":"empty filename"}), 400

    fname = f"{uuid.uuid4().hex}_{secure_filename(f.filename)}"
    path = UPLOAD_FOLDER / fname
    f.save(path)

    text = extract_text_from_pdf(str(path))
    if not text.strip():
        return jsonify({"error":"no text extracted"}), 400

    chunks = chunk_text(text, chunk_size_words=300, overlap_words=60)
    embeddings = EMBEDDER.encode(chunks, show_progress_bar=False, convert_to_numpy=True)

    if HAS_FAISS:
        faiss.normalize_L2(embeddings)
    idx_type, idx = build_index(embeddings)

    doc_id = uuid.uuid4().hex
    DOCS[doc_id] = {
        "passages": chunks,
        "embeddings": embeddings,
        "index": idx,
        "index_type": idx_type
    }

    return jsonify({"doc_id": doc_id, "n_passages": len(chunks)}), 200

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(force=True)
    if not data or "doc_id" not in data or "question" not in data:
        return jsonify({"error":"doc_id and question required"}), 400
    doc_id = data["doc_id"]
    question = data["question"].strip()
    if doc_id not in DOCS:
        return jsonify({"error":"unknown doc_id"}), 404
    if not question:
        return jsonify({"error":"empty question"}), 400

    doc = DOCS[doc_id]
    q_emb = EMBEDDER.encode([question], convert_to_numpy=True)
    if HAS_FAISS:
        faiss.normalize_L2(q_emb)
    retrieved = search_index(doc, q_emb, top_k=5)

    # assemble context from top passages (limit length)
    context_parts = []
    for score, passage in retrieved[:5]:
        context_parts.append(f"(score={score:.3f}) {passage}")
    context_text = "\n\n".join(context_parts)

    # Build prompt instructing Granite to use ONLY the context
    prompt = (
        "You are StudyMate — answer using ONLY the context below. "
        "If the answer is not present in the context, say: 'I could not find the answer in the document.'\n\n"
        f"Context:\n{context_text}\n\nQuestion: {question}\n\nAnswer:"
    )

    # If HF token provided, call Hugging Face Inference API
    answer = None
    hf_info = None
    if HF_API_TOKEN:
        headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
        url = f"https://api-inference.huggingface.co/models/{HF_MODEL}"
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 512,
                "temperature": 0.0,
                "return_full_text": False
            }
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            if resp.status_code == 200:
                # Inference API returns list of generated items or dict; handle common shapes
                result = resp.json()
                if isinstance(result, list) and len(result) > 0 and "generated_text" in result[0]:
                    answer = result[0]["generated_text"].strip()
                elif isinstance(result, dict) and "generated_text" in result:
                    answer = result["generated_text"].strip()
                else:
                    # Some models return a single string
                    if isinstance(result, list) and len(result) > 0 and isinstance(result[0], dict):
                        # try to extract text-like fields
                        text_candidates = [v for v in result[0].values() if isinstance(v, str)]
                        if text_candidates:
                            answer = text_candidates[0].strip()
                        else:
                            answer = str(result)
                    else:
                        answer = str(result)
                hf_info = {"status": "ok", "http_status": resp.status_code}
            else:
                hf_info = {"status": "error", "http_status": resp.status_code, "body": resp.text}
                answer = "(hf error) Could not generate answer: " + resp.text[:500]
        except Exception as e:
            answer = f"(hf exception) {str(e)}"
            hf_info = {"status": "exception", "error": str(e)}
    else:
        # No HF token — fallback: return concatenated top passages
        top_passages = "\n\n---\n\n".join([p for s,p in retrieved[:3]])
        # check very low similarity -> indicate not found
        if all(s < 0.05 for s, _ in retrieved):
            answer = "I could not find a relevant answer in the document."
        else:
            answer = "Top relevant passages:\n\n" + top_passages

    return jsonify({
        "answer": answer,
        "retrieved": [{"score": float(s), "passage": p[:1200]} for s,p in retrieved],
        "hf_info": hf_info
    }), 200

if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", 7860))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    print(f"Starting StudyMate on http://{host}:{port} (debug={debug})")
    app.run(host=host, port=port, debug=debug)
