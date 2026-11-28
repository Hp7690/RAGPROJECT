"""Core RAG logic: load -> chunk -> embed -> FAISS index -> retrieve -> generate."""
import io
import json
import os

import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STORE_DIR = os.path.join(BASE_DIR, "storage")        # saved index (permanent)
DOCS_DIR = os.path.join(BASE_DIR, "saved_docs")      # saved original files (permanent)
_embedder = None

# Load keys from a local .env file (never committed to git)
_env_path = os.path.join(BASE_DIR, ".env")
if os.path.exists(_env_path):
    for _line in open(_env_path, encoding="utf-8"):
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ[_k.strip()] = _v.strip().strip('"')



def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def load_file(name: str, data: bytes):
    """Return list of (location, text). Supports PDF and TXT."""
    if name.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return [(f"page {i + 1}", p.extract_text() or "") for i, p in enumerate(reader.pages)]
    return [("text", data.decode("utf-8", errors="ignore"))]


def chunk_text(text: str, size: int = 800, overlap: int = 150):
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


class RAGIndex:
    def __init__(self):
        self.index = None
        self.chunks = []

    def add_documents(self, files):
        """files: list of (filename, bytes). Returns number of chunks added."""
        new = []
        for name, data in files:
            for loc, text in load_file(name, data):
                for c in chunk_text(text):
                    new.append({"text": c, "source": name, "loc": loc})
        if not new:
            return 0
        emb = get_embedder().encode(
            [c["text"] for c in new], normalize_embeddings=True, show_progress_bar=False
        ).astype("float32")
        if self.index is None:
            self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)
        self.chunks.extend(new)
        return len(new)

    def save(self, folder: str = STORE_DIR):
        """Persist index + chunks to disk so they survive app restarts."""
        if self.index is None:
            return
        os.makedirs(folder, exist_ok=True)
        faiss.write_index(self.index, os.path.join(folder, "index.faiss"))
        with open(os.path.join(folder, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False)

    @classmethod
    def load(cls, folder: str = STORE_DIR):
        """Load a previously saved index (empty index if nothing saved yet)."""
        obj = cls()
        ip, cp = os.path.join(folder, "index.faiss"), os.path.join(folder, "chunks.json")
        if os.path.exists(ip) and os.path.exists(cp):
            obj.index = faiss.read_index(ip)
            with open(cp, encoding="utf-8") as f:
                obj.chunks = json.load(f)
        return obj

    def search(self, query: str, k: int = 4):
        if self.index is None:
            return []
        q = get_embedder().encode([query], normalize_embeddings=True).astype("float32")
        scores, idxs = self.index.search(q, min(k, len(self.chunks)))
        return [dict(self.chunks[i], score=float(s)) for s, i in zip(scores[0], idxs[0]) if i != -1]


_PREFERRED = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "moonshotai/kimi-k2-instruct",
    "qwen/qwen3-32b",
]
_model_cache = None


def pick_model(client):
    """Pick a chat model that actually exists on this Groq account."""
    global _model_cache
    env = os.getenv("LLM_MODEL")
    if env:
        return env
    if _model_cache:
        return _model_cache
    ids = [m.id for m in client.models.list().data]
    for p in _PREFERRED:
        if p in ids:
            _model_cache = p
            return p
    skip = ("whisper", "guard", "tts", "playai", "orpheus", "safeguard", "compound")
    chat = [i for i in ids if not any(s in i.lower() for s in skip)]
    if not chat:
        raise RuntimeError("No chat model available on this Groq account")
    _model_cache = chat[0]
    return chat[0]


def generate_answer(question: str, contexts):
    """Ask the LLM using retrieved context. Returns None if no API key is set."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return None
    from groq import Groq

    if contexts:
        context = "\n\n".join(
            f"[{i + 1}] ({c['source']}, {c['loc']}) {c['text']}" for i, c in enumerate(contexts)
        )
    else:
        context = "(no documents available)"
    messages = [
        {
            "role": "system",
            "content": "You are a helpful Python programming tutor. First use the given context "
            "and cite it like [1], [2], but only when the context is directly about the question topic; ignore unrelated context and never mention it. If the context does not contain the answer, answer from "
            "your own Python knowledge and begin with: 'Note: not found in the documents, "
            "answering from general knowledge.' Give clear explanations with short code examples.",
        },
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    client = Groq(api_key=key)
    resp = client.chat.completions.create(
        model=pick_model(client),
        messages=messages,
        temperature=0.2,
    )
    return resp.choices[0].message.content


def save_original_file(name: str, data: bytes):
    os.makedirs(DOCS_DIR, exist_ok=True)
    with open(os.path.join(DOCS_DIR, os.path.basename(name)), "wb") as f:
        f.write(data)


def clear_all():
    """Delete saved index and saved original files."""
    import shutil

    shutil.rmtree(STORE_DIR, ignore_errors=True)
    shutil.rmtree(DOCS_DIR, ignore_errors=True)
