import atexit
import os
import re
import time
import chromadb
import ollama
import yaml
from rank_bm25 import BM25Okapi
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

console = Console()

COMMANDS = ["/quotes", "/notes", "/exit"]
HISTORY_FILE = os.path.expanduser("~/.rag_history")

# readline gives input() arrow-key editing, Up/Down history and Tab completion
try:
    import readline
except ImportError:                      # not available on Windows; plain input still works
    readline = None


def setup_line_editing():
    if readline is None:
        return
    try:
        readline.read_history_file(HISTORY_FILE)          # questions from previous sessions
    except (FileNotFoundError, OSError):
        pass
    readline.set_history_length(500)
    atexit.register(readline.write_history_file, HISTORY_FILE)

    def complete(text, state):                             # Tab completes /commands
        matches = [c for c in COMMANDS if c.startswith(text)]
        return matches[state] if state < len(matches) else None

    readline.set_completer(complete)
    readline.set_completer_delims(" \t\n")                 # treat "/quotes" as one word
    if "libedit" in (readline.__doc__ or ""):              # macOS system Python uses libedit
        readline.parse_and_bind("bind ^I rl_complete")
    else:
        readline.parse_and_bind("tab: complete")


def ask_user():
    console.print()                                        # blank line before the prompt
    if readline is None:
        return console.input("[bold cyan]You ›[/bold cyan] ").strip()
    # Give the prompt to input() itself so readline knows where typing starts.
    # \001 and \002 mark the colour codes as zero-width, so editing doesn't overwrite the prompt.
    return input("\001\033[1;36m\002You ›\001\033[0m\002 ").strip()

SYSTEM_PROMPT = """You are a friendly study tutor. Use ONLY the numbered notes.
Reply in exactly two sections:

QUOTES:
Copy the sentence(s) from the notes that answer the question, each starting with its note number like [2].

ANSWER:
Explain the answer to a student in 2-4 short, natural sentences or bullet points.
Cite note numbers like [2] after each fact. Do not mention file names or page numbers.

If the notes only partly answer the question, explain what they do say.
Only if NONE of the notes mention the topic, write "Not in your notes." in the ANSWER section."""


# ---------- Search ----------

# Tokenizer pulls out every word in the text and returns them in a list
def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:[-+][a-z0-9]+)*\+?", text.lower())


def build_keyword_index(collection):
    all_chunk_info = collection.get(include=["documents", "metadatas"])
    chunk_info = []
    for chunk_id, text, metadata in zip(all_chunk_info["ids"], all_chunk_info["documents"],
                                        all_chunk_info["metadatas"]):
        chunk_info.append({"id": chunk_id, "text": text, "metadata": metadata})
    bm25 = BM25Okapi([tokenize(chunk["text"]) for chunk in chunk_info])
    return bm25, chunk_info


def keyword_search(bm25, chunks, question, n=20):
    # One score per chunk: higher = more (and rarer) matching words
    scores = bm25.get_scores(tokenize(question))
    ranked = sorted(zip(scores, chunks), key=lambda pair: pair[0], reverse=True)
    return [chunk["id"] for score, chunk in ranked[:n]]


def vector_search(embed_model, collection, question, n=20):
    query_vec = ollama.embed(model=embed_model, input="search_query: " + question)["embeddings"]
    results = collection.query(query_embeddings=query_vec, n_results=n)
    return results["ids"][0]                       # ids of the closest chunks, best first


def RRF(*rankings):
    points = {}
    for ranking in rankings:
        for position, chunk_id in enumerate(ranking, start=1):
            points[chunk_id] = points.get(chunk_id, 0) + 1 / (60 + position)
    return sorted(points, key=points.get, reverse=True)


def hybrid_search(embed_model, collection, bm25, chunks, query, k=3):
    by_keywords = keyword_search(bm25, chunks, query)
    by_vector = vector_search(embed_model, collection, query)
    best_ids = RRF(by_keywords, by_vector)[:k]
    chunks_by_id = {chunk["id"]: chunk for chunk in chunks}
    return [chunks_by_id[chunk_id] for chunk_id in best_ids]


# ---------- Answering ----------

def build_context(texts):
    return "\n\n".join(f"Note {i}:\n{text}" for i, text in enumerate(texts, start=1))


def split_reply(reply):
    """Split 'QUOTES: ... ANSWER: ...' into (quotes, answer). If the model ignores the format, return everything."""
    parts = re.split(r"(?im)^[\s*#]*answer\s*:[\s*]*", reply, maxsplit=1)
    if len(parts) == 2:
        quotes = re.sub(r"(?im)^[\s*#]*quotes?\s*:[\s*]*", "", parts[0]).strip()
        return quotes, parts[1].strip()
    return "", reply.strip()


def cited_numbers(answer):
    """Note numbers used in the answer: handles [1], [2][3] and [1, 3]."""
    nums = set()
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        nums.update(int(n) for n in re.findall(r"\d+", group))
    return nums


def pages_text(meta):
    if meta["page_start"] == meta["page_end"]:
        return f"p. {meta['page_start']}"
    return f"pp. {meta['page_start']}-{meta['page_end']}"


# ---------- Display ----------

def show_welcome(collection, chunks, chat_model):
    files = sorted({chunk["metadata"]["source"] for chunk in chunks})
    console.print(Panel.fit(
        f"[bold]Ask questions about your notes.[/bold]\n"
        f"[dim]{len(files)} PDFs · {collection.count()} chunks · model: {chat_model}[/dim]\n\n"
        "[cyan]/quotes[/cyan]  show or hide the quotes each answer is based on\n"
        "[cyan]/notes[/cyan]   show the full text of the notes used for the last answer\n"
        "[cyan]/exit[/cyan]    quit\n\n"
        "[dim]← → to edit · ↑ ↓ for previous questions · Tab completes commands[/dim]",
        title="📚 Study assistant", border_style="cyan", padding=(1, 2),
    ))


def show_answer(answer, quotes, top_chunks, seconds, show_quotes):
    if show_quotes and quotes:
        console.print(Panel(escape(quotes), title="Based on", border_style="dim", padding=(0, 1)))

    console.print(Panel(Markdown(answer), title="Answer", title_align="left",
                        border_style="green", padding=(0, 2)))

    cited = cited_numbers(answer)
    table = Table(box=box.SIMPLE, show_header=True, header_style="bold", pad_edge=False)
    table.add_column("", width=4)
    table.add_column("Source")
    table.add_column("Pages")
    for i, chunk in enumerate(top_chunks, start=1):
        meta = chunk["metadata"]
        style = None if i in cited else "dim"            # notes the answer didn't use are greyed out
        table.add_row(f"\\[{i}]", escape(meta["source"].removesuffix(".pdf")), pages_text(meta), style=style)
    console.print(table)

    if not cited:
        console.print("[yellow]No citations in this answer. Check it against your notes (/notes).[/yellow]")
    console.print(f"[dim]Answered in {seconds:.1f}s[/dim]")


def show_notes(top_chunks):
    if not top_chunks:
        console.print("[dim]Ask a question first.[/dim]")
        return
    for i, chunk in enumerate(top_chunks, start=1):
        meta = chunk["metadata"]
        title = f"[{i}] {escape(meta['source'].removesuffix('.pdf'))}, {pages_text(meta)}"
        console.print(Panel(escape(chunk["text"]), title=title, title_align="left", border_style="dim"))


# ---------- Main loop ----------

def main():
    with open("config.yaml", "r") as file:
        config = yaml.safe_load(file)
    embed_model = config["EMBED_MODEL"]
    chat_model = config["CHAT_MODEL"]
    k, temp, num_ctx = config["k"], config["temp"], config["num_ctx"]

    client = chromadb.PersistentClient(path=config["db_path"])
    try:
        collection = client.get_collection(config["vector_db_name"])
    except Exception:
        raise SystemExit(f"No collection '{config['vector_db_name']}' in {config['db_path']}. Run: python ingest.py")
    if collection.count() == 0:
        raise SystemExit("The database is empty. Run: python ingest.py")

    bm25, chunks = build_keyword_index(collection)       # built once, not on every question
    setup_line_editing()
    show_welcome(collection, chunks, chat_model)

    show_quotes = False
    last_chunks = []
    while True:
        try:
            question = ask_user()
        except (KeyboardInterrupt, EOFError):
            break
        if not question:
            continue
        if question == "/exit":
            break
        if question == "/quotes":
            show_quotes = not show_quotes
            console.print(f"[dim]Quotes {'on' if show_quotes else 'off'}.[/dim]")
            continue
        if question == "/notes":
            show_notes(last_chunks)
            continue

        start = time.time()
        try:
            with console.status("[cyan]Searching your notes and thinking...[/cyan]"):
                top_chunks = hybrid_search(embed_model, collection, bm25, chunks, question, k)
                reply = ollama.chat(
                    model=chat_model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"Notes:\n\n{build_context([c['text'] for c in top_chunks])}\n\n"
                                                    f"Question: {question}"},
                    ],
                    think=False,
                    options={"temperature": temp, "num_ctx": num_ctx},
                )
        except ConnectionError:
            console.print("[red]Can't reach Ollama. Open the Ollama app and try again.[/red]")
            continue

        quotes, answer = split_reply(reply["message"]["content"])
        last_chunks = top_chunks
        show_answer(answer, quotes, top_chunks, time.time() - start, show_quotes)

    console.print("[dim]Bye![/dim]")


if __name__ == "__main__":
    main()
