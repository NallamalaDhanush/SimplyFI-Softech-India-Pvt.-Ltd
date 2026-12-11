"""Run with: streamlit run app.py"""
from pathlib import Path
from io import BytesIO
import hashlib
import os

import streamlit as st
from dotenv import load_dotenv

from rag import DEFAULT_DATA, LOCAL_MODEL, RAGIndex, answer_question, load_dataset

load_dotenv(Path(__file__).parent / ".env")
st.set_page_config(page_title="CampusQuery | Dataset Chatbot", page_icon="🎓", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1040px;padding-top:2rem;padding-bottom:5rem}
.hero {background:linear-gradient(115deg,#122b54,#2255a8);color:#fff;padding:26px 30px;border-radius:18px;margin-bottom:20px}
.hero h1 {color:white;font-size:32px;margin:0 0 4px;padding:0}
.hero p {color:#d4e4ff;margin:0;font-size:15px}
[data-testid="stChatMessage"] {border:1px solid #dde6f3;border-radius:15px;margin-bottom:12px;padding:16px}
</style>
<div class="hero"><h1>🎓 CampusQuery</h1><p>Dataset-grounded college FAQ assistant • Ask, retrieve, verify.</p></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Chatbot settings")
    mode_label = st.radio("Answer mode", ["Offline demo (no API key)", "Full RAG (local Hugging Face LLM)", "Full RAG (Groq API)"],
                          index=2 if os.getenv("GROQ_API_KEY") else 0)
    full = mode_label.startswith("Full")
    groq_mode = mode_label.endswith("(Groq API)")
    local_mode = full and not groq_mode
    api_key = ""
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    if groq_mode:
        api_key = st.text_input("Groq API key", value=os.getenv("GROQ_API_KEY", ""), type="password")
        model = st.text_input("Groq model ID", value=model)
        st.caption("Uses an open-weight model via Groq. Only retrieved records are sent to Groq.")
    elif local_mode:
        model = LOCAL_MODEL
        st.caption("Sentence Transformers + FAISS + Qwen2.5-0.5B-Instruct. First use downloads open-weight models; runs on CPU.")
    else:
        st.caption("Local TF-IDF retrieval and extractive answers. No model download or API key needed; not the LLM pipeline.")
    k = st.slider("Top-k retrieval", 1, 5, 3)
    upload = st.file_uploader("Upload your own FAQ dataset", type=["csv", "json"],
                              help="Required columns: question and answer. Optional: category, keywords.")
    st.caption("Use a non-sensitive dataset. Groq mode sends retrieved rows to the configured API; local modes keep inference on your device.")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

@st.cache_resource(show_spinner=False)
def make_index(data_bytes: bytes, filename: str, backend: str):
    frame = load_dataset(BytesIO(data_bytes), filename)
    return RAGIndex(frame, backend=backend)

file_name = upload.name if upload else DEFAULT_DATA.name
data_bytes = upload.getvalue() if upload else DEFAULT_DATA.read_bytes()
backend = "semantic" if full else "offline"
try:
    with st.spinner("Preparing searchable dataset…"):
        index = make_index(data_bytes, file_name, backend)
except Exception as exc:
    st.error(f"Could not prepare dataset ({type(exc).__name__}). Check its columns or switch to Offline demo if the embedding model cannot download.")
    st.stop()

signature = (hashlib.sha256(data_bytes).hexdigest(), backend, model)
if "messages" not in st.session_state or st.session_state.get("signature") != signature:
    st.session_state.messages = []
    st.session_state.signature = signature

a,b,c = st.columns(3)
a.metric("Source records", len(index.frame))
b.metric("Categories", index.frame.category.nunique())
c.metric("Retrieval", "FAISS" if full else "TF-IDF")
if upload is None:
    st.caption("Source: fictional CampusQuery College FAQ dataset (educational sample; not an actual institution).")
else:
    st.caption(f"Source: {file_name}")

chat, data = st.tabs(["Chat", "Dataset & evaluation"])
with data:
    st.subheader("Cleaned FAQ records")
    st.dataframe(index.frame[["id","category","question","answer"]], hide_index=True, use_container_width=True)
    import pandas as pd
    reports = [("TF-IDF offline demo", "test_results.csv"),
               ("Sentence Transformers + FAISS (no LLM)", "test_results_semantic.csv"),
               ("Full local RAG (Qwen)", "test_results_local.csv"),
               ("Full Groq RAG", "test_results_full.csv")]
    available = [(label, Path(__file__).parent / "tests" / filename) for label, filename in reports if (Path(__file__).parent / "tests" / filename).is_file()]
    if available:
        st.subheader("Recorded evaluation")
        selected_report = st.selectbox("Evaluation method", [label for label, _ in available], index=len(available)-1)
        report = next(path for label, path in available if label == selected_report)
        results = pd.read_csv(report)
        st.caption("Actual recorded test results for the bundled sample dataset, not the uploaded dataset.")
        st.metric("Passed", f"{(results['grounded'] == 'PASS').sum()} / {len(results)}")
        st.dataframe(results, hide_index=True, use_container_width=True)

def display_answer(record):
    with st.chat_message("assistant"):
        st.write(record["answer"])
        if record["source"]:
            st.caption(f"Source: {record['source'].source_id} · {record['source'].category} · {record['source'].score:.3f} similarity")
        if record["status"] != "OK":
            st.warning(record["status"])
        if record["hits"]:
            with st.expander("Retrieved records and similarity scores"):
                for h in record["hits"]:
                    st.markdown(f"**{h.source_id} — {h.category}** · {h.score:.3f}")
                    st.write(h.question)
                    st.write(h.answer)

with chat:
    if not st.session_state.messages:
        st.info("Ask a question about admissions, academics, library, hostel, fees, or other topics in the dataset.")
        st.caption("Try a question:")
        st.markdown("• What are the library opening hours?  \n• How much is the annual hostel fee?  \n• Does the college offer a swimming pool?")
    for record in st.session_state.messages:
        if record["role"] == "user":
            with st.chat_message("user"):
                st.write(record["content"])
        else:
            display_answer(record)
    if question := st.chat_input("Ask a question about the dataset…", disabled=groq_mode and not bool(api_key)):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
        with st.spinner("Retrieving evidence…"):
            result = answer_question(index, question, k=k, mode="groq" if groq_mode else "local" if local_mode else "offline",
                                     api_key=api_key, model=model)
        record = {"role": "assistant", "answer": result.answer, "source": result.source,
                  "hits": result.retrieved, "status": result.status}
        st.session_state.messages.append(record)
        st.rerun()
    if groq_mode and not api_key:
        st.warning("Enter a Groq API key in the sidebar to enable questions in Full RAG mode.")
