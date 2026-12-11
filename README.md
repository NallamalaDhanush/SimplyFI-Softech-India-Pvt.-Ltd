# CampusQuery — RAG-Based Dataset Chatbot

A college assignment implementing an FAQ chatbot that answers **only** from the supplied dataset and refuses when information is missing.

## Features
- 24 original sample FAQ records across ten college service categories.
- CSV/JSON loading, cleaning of blank/duplicate records, one searchable chunk per FAQ.
- Sentence Transformers (all-MiniLM-L6-v2) for 384-dimensional normalized embeddings and FAISS IndexFlatIP for top-k cosine similarity.
- Local open-weight Hugging Face LLM (Qwen2.5-0.5B-Instruct) or Groq API (configurable model).
- Strict evidence selection: Groq chooses an ID (or null); the local LLM verifies the best intent-gated record via constrained Yes/No decoding. The app displays only the supported record's verbatim answer. Unknown IDs, missing evidence and generation errors cannot introduce new facts. This constrains hallucination but does not guarantee correct evidence selection.
- Streamlit chat, conversation history, source IDs, similarity scores, configurable top-k, upload-your-own FAQ dataset, and evaluation tab.
- Optional no-download offline demo (TF-IDF + conservative extractive selection; **not** an LLM/RAG evaluation).

## Dataset

`data/college_faq.csv` is an original fictional college FAQ dataset authored for this assignment. It does not represent KLU or any real institution. Fields: id, category, question, answer, keywords. Each row is a self-contained record; the question/category/keywords are embedded for intent retrieval and the complete question/answer is provided as context. Source IDs are assigned after cleaning. Answers remain exact source text.

A custom CSV/JSON upload must contain `question` and `answer` fields; `category` and `keywords` are optional. JSON should be an array of objects. Blank records are discarded and duplicate questions retain the first answer; missing category defaults to General. Uploaded data is used in the current app session. Full Groq mode transmits retrieved rows to a third-party API; use non-sensitive data.

## Windows setup (PowerShell)

1. Extract the ZIP and open the `RAG_College_Chatbot` folder in VS Code.
2. Install Python **3.11 or 3.12** from https://www.python.org/downloads/ if needed.
3. Open the terminal in the project folder and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If you have Python 3.11 instead, change `py -3.12` to `py -3.11`. Open http://localhost:8501 if a browser does not open automatically. The direct venv Python commands avoid PowerShell activation-policy problems.

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Choose your mode

**Full RAG (local Hugging Face LLM):** Select this in the sidebar. The first retrieval downloads the embedding model (about 90 MB); the first question downloads the small Qwen model (about 1 GB). Allow time for the initial downloads and CPU inference. No API key needed. Recommended for a complete assignment demonstration. Models are cached on your computer and not bundled in the ZIP. A machine with 8 GB RAM or more is recommended.

**Full RAG (Groq API):** Obtain your own API key from https://console.groq.com/keys, enter it in the sidebar, or copy `.env.example` to `.env` and set GROQ_API_KEY. The default model ID is `llama-3.3-70b-versatile`; change GROQ_MODEL/the sidebar model ID if your account has a different JSON-capable model available. Never commit or share the key. Requires internet and an active key. Rate limits may apply.

**Offline demo:** Default quick-start mode requires no model weights or API key. To install only the lightweight dependencies, replace `requirements.txt` with `requirements-offline.txt` in the install command. This mode is useful for testing the app, but use full RAG mode for the technology requirement.

## Architecture

```mermaid
flowchart TD
    A[CSV or JSON FAQ Dataset] --> B[Pandas clean and prepare rows]
    B --> C[Sentence Transformers embeddings]
    C --> D[FAISS normalized vector index]
    Q[User question] --> E[Query embedding]
    E --> D
    D --> F[Top-k relevant records]
    F --> G[Grounding prompt plus question]
    G --> H[Local Qwen LLM or Groq LLM]
    H --> I[Validate source ID]
    I --> J[Exact dataset answer or refusal]
    J --> K[Streamlit chat with sources]
```

The retrieval threshold excludes low-similarity records. The generation prompt explicitly states:

> Answer using only the retrieved context. If the context does not contain the answer, say: "I could not find this information in the provided dataset." Do not invent facts.

The LLM receives only the retrieved context and current question, not previous chat turns or the full dataset. Groq returns a structured source ID; the local LLM independently verifies the most relevant candidate after an intent-term coverage gate, using constrained Yes/No next-token decoding. The application verifies that any selected ID belongs to the candidate set and renders the original answer. Chat history is visual only; follow-up questions should be self-contained. Similarity is a retrieval score, not a probability.

## Evaluation

From the project directory, run any of the following using your virtual environment's Python:

```bash
python evaluate.py
python evaluate.py --semantic-offline
python evaluate.py --local
python evaluate.py --full
python -m unittest discover -s tests -v
```

The first uses TF-IDF; the second evaluates Sentence Transformers + FAISS with no LLM; the third uses the local Hugging Face model; the fourth requires a valid Groq API key. Each run writes a different CSV under `tests/`. The full pipeline tests distinguish a true refusal from an API failure. The unit test suite includes a mocked Groq SDK request, not a live service test.

See the test report for actual recorded results and limitations. Screenshots are actual Streamlit captures; their labels identify the mode used.

## Troubleshooting

- **Missing package:** install with the same Python used to launch Streamlit.
- **Model download fails:** verify internet access and enough disk space; retry or use Offline demo.
- **CPU inference is slow:** the small model runs locally; first load takes longer. Groq mode offers a hosted alternative.
- **Groq key/model error:** check the key, rate limits, and model ID; the chatbot refuses instead of inventing an answer.
- **Unsupported question:** the specified refusal is correct if no FAQ answers it. Try rephrasing an in-dataset question if retrieval is ambiguous.

## Project layout

- `app.py` — Streamlit interface
- `rag.py` — data loading, embeddings, retrieval, prompt, model adapters, evidence validation
- `evaluate.py` — reproducible evaluation runner
- `data/college_faq.csv` — original dataset
- `tests/` — evaluation questions, recorded CSV results, unit tests and report
- `screenshots/` — actual working interface screenshots
- `requirements.txt` — full dependencies
- `requirements-offline.txt` — optional lightweight dependencies
- `.env.example` — environment variable template (no credentials)
