# 📚 Local RAG Study Assistant

**A private, offline study assistant that answers questions from your lecture PDFs with page-level citations.**

Ask a question in plain English and get a short answer built only from your own notes, with every point cited back to the exact PDF and pages. The language model, the embedding model and the vector database all run locally, so it works without internet.

```
You › What is MALT?
╭─ Answer ─────────────────────────────────────────────────────────────╮
│ • MALT (mucosa-associated lymphoid tissue) is lymphatic tissue that  │
│   combines with the epithelium lining the mucosa [1].                │
│ • It is the immune barrier in areas in direct contact with the       │
│   outside environment, such as the gut and nasal passages [1].       │
╰──────────────────────────────────────────────────────────────────────╯
 [1]  Adaptive Immune Response    p. 7
 [2]  Disruptions In The Immune System   p. 5
```

## ⚠️ Academic integrity: for studying only
 
**This project is for educational purposes only. I do not condone using it, or any AI tool, to cheat in exams or assessments.**
 
- **Do not use it during exams, tests or any graded assessment**
- Running AI tools such as local LLMs during exams is generally not allowed unless explicitly permitted. 
You are responsible for how you use this software. Answers can also be wrong, so always check them against your notes and lecture materials.

---

## Features

- **Fully offline**: [Ollama](https://ollama.com) runs the models, [ChromaDB](https://www.trychroma.com) stores the vectors on disk.
- **Reads text inside images**: figures and diagram labels are read with OCR (Tesseract), keeping only high-confidence words.
- **Semantic chunking**: notes are split where the topic changes, not at a fixed number of characters.
- **Hybrid search**: keyword search (BM25) and meaning-based vector search, combined with Reciprocal Rank Fusion, so both exact terms (`MAC`, `IL-2`, `CD4+`) and reworded questions find the right notes.
- **Page-level citations**: answers cite `[1]`, `[2]`; the reference list is built from metadata, so file names and pages are always exact.
- **Grounded answers**: the model quotes the supporting sentences before answering (hidden by default, shown with `/quotes`).

## How it works

```
INGESTION  (python ingest.py)
  PDFs ──► page text + OCR of figures ──► clean ──► split into sentences
       ──► embed sentences ──► semantic chunking (≤ 1500 chars)
       ──► embed chunks ──► ChromaDB  (text + vector + file + pages)

QUESTION  (python run_RAG.py)
  question ──► BM25 keyword ranking ─┐
           └─► vector ranking ───────┴─► Reciprocal Rank Fusion ──► top k chunks
           ──► local LLM (quote, then answer with [n] citations) ──► answer + references
```

1. **Read**: PyMuPDF extracts each page's text. Images are OCR'd with Tesseract; pages with no text layer (scans) are OCR'd whole.
2. **Chunk**: each sentence is embedded and compared with the average embedding of the growing chunk; a new chunk starts when the topic shifts or the chunk gets too long. Every chunk remembers its file and pages.
3. **Store**: chunks are embedded with `nomic-embed-text` and saved in ChromaDB.
4. **Search**: the question is ranked against all chunks twice (by keywords and by meaning), and the two rankings are merged.
5. **Answer**: the top chunks are sent to the local model as numbered notes. It quotes the relevant sentences, then answers and cites the note numbers.

## Quickstart

### 1. Install the prerequisites

- **Python 3.12** (e.g. with [Miniforge](https://github.com/conda-forge/miniforge) or `venv`)
- **Ollama**: download from [ollama.com](https://ollama.com), open it, then pull the models.
  These are the defaults the project was built and tested with:
  ```bash
  ollama pull nomic-embed-text
  ollama pull qwen3.5:0.8b
  ```
  You can use **any model from the [Ollama library](https://ollama.com/library)** (Pull it, then update `config.yaml`.)

- **Tesseract** (for text inside images):

  ```bash
  brew install tesseract              # macOS
  sudo apt install tesseract-ocr      # Linux
  ```

### 2. Install the Python packages

```bash
pip install -r requirements.txt
```

### 3. Index your notes

Put your PDFs in a folder (or try the included `sample_notes/`), set `notes_directory` in `config.yaml`, then run:

```bash
python ingest.py
```

Re-run it whenever you add or change notes.

### 4. Ask questions

```bash
python run_RAG.py
```

| Command | What it does |
|---|---|
| any question | search your notes and answer with citations |
| `/quotes` | show or hide the sentences each answer is based on |
| `/notes` | show the full text of the notes behind the last answer |
| `/exit` | quit (Ctrl+C also works) |

## Configuration

All settings live in `config.yaml`:

| Key | Example | Meaning |
|---|---|---|
| `EMBED_MODEL` | `nomic-embed-text` | model that turns text into vectors |
| `CHAT_MODEL` | `qwen3.5:0.8b` | model that writes the answers |
| `notes_directory` | `sample_notes` | folder with your PDFs |
| `db_path` | `./chroma_db` | where the database is saved |
| `vector_db_name` | `immunology` | name of the collection |
| `k` | `3` | how many chunks the model reads per question |
| `temp` | `0.2` | answer randomness (low = closer to the notes) |
| `num_ctx` | `8192` | the model's reading window in tokens (must fit all k chunks) |

If you change `EMBED_MODEL`, re-run `ingest.py`: vectors from different models can't be compared.

## Project structure

```
├── ingest.py          read, OCR, chunk, embed and store a folder of PDFs
├── run_RAG.py         terminal chat: hybrid search + cited answers
├── config.yaml        all settings
├── requirements.txt
├── sample_notes/      OpenStax Biology 2e, Chapter 42 (The Immune System)
└── notebooks/         RAG v1 → v4: how the project evolved
```

## Limitations

- The 0.8B model can still mix up relationships or add facts from its own training. Check important answers against the cited pages (`/notes`).
- OCR of charts and plots is noisy, and text in complex diagrams can be missed.
- Broad questions ("summarise the whole chapter") need more chunks than a small model can read at once.
- Each question is answered independently; follow-up questions don't remember the previous one.


## Acknowledgements

Sample notes are from **[OpenStax Biology 2e](https://openstax.org/details/books/biology-2e)**, Chapter 42 *The Immune System*, by Mary Ann Clark, Jung Choi and Matthew Douglas (OpenStax, Rice University), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Download for free at https://openstax.org/details/books/biology-2e.
