import streamlit as st

from rag import RAGIndex, clear_all, generate_answer, save_original_file

st.set_page_config(page_title="RAG Document Q&A", page_icon="📚")
st.title("📚 RAG Document Q&A")
st.caption("Upload PDF/TXT files, then ask questions about them.")

if "rag" not in st.session_state:
    st.session_state.rag = RAGIndex.load()  # loads previously saved documents
    st.session_state.indexed = {c["source"] for c in st.session_state.rag.chunks}
    st.session_state.messages = []

# Auto-index every PDF/TXT in the docs/ folder (always available, no upload needed)
import os

_docs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
if os.path.isdir(_docs):
    _new = []
    for _f in sorted(os.listdir(_docs)):
        if _f.lower().endswith((".pdf", ".txt")) and _f not in st.session_state.indexed:
            with open(os.path.join(_docs, _f), "rb") as _fh:
                _new.append((_f, _fh.read()))
    if _new:
        with st.spinner("Indexing built-in documents..."):
            st.session_state.rag.add_documents(_new)
        st.session_state.indexed.update(n for n, _ in _new)
        st.session_state.rag.save()

with st.sidebar:
    st.header("1. Upload documents")
    files = st.file_uploader("PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True)
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 8, 4)
    if st.button("Index documents") and files:
        new_files = [(f.name, f.read()) for f in files if f.name not in st.session_state.indexed]
        with st.spinner("Chunking and embedding..."):
            n = st.session_state.rag.add_documents(new_files)
        for name, data in new_files:
            save_original_file(name, data)
        st.session_state.rag.save()  # permanent save
        st.session_state.indexed.update(name for name, _ in new_files)
        st.success(f"Indexed {n} chunks from {len(new_files)} file(s).")
    st.write(f"Total chunks: **{len(st.session_state.rag.chunks)}**")
    if st.session_state.indexed:
        st.caption("Saved files: " + ", ".join(sorted(st.session_state.indexed)))
    if st.button("🗑️ Delete all saved data"):
        clear_all()
        st.session_state.rag = RAGIndex()
        st.session_state.indexed = set()
        st.session_state.messages = []
        st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if q := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        ctx = st.session_state.rag.search(q, k=top_k)
        # ignore weak matches so unrelated chunks don't mislead the answer
        ctx = [c for c in ctx if c["score"] >= 0.35]
        if not ctx:
            ans = generate_answer(q, []) or "Please upload and index a document first."
        else:
            ans = generate_answer(q, ctx) or (
                "⚠️ GROQ_API_KEY not set, showing retrieved passages only:\n\n"
                + "\n\n".join(f"**[{i+1}]** {c['text']}" for i, c in enumerate(ctx))
            )
        st.markdown(ans)
        if ctx:
            with st.expander("Sources"):
                for i, c in enumerate(ctx, 1):
                    st.markdown(f"**[{i}] {c['source']} ({c['loc']})**, score {c['score']:.2f}")
                    st.caption(c["text"])
    st.session_state.messages.append({"role": "assistant", "content": ans})
