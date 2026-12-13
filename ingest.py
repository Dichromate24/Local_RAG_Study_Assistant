import argparse
import io
import pymupdf
import ollama, chromadb
import re
import numpy as np
from pathlib import Path
from PIL import Image
import pytesseract
from pytesseract import Output
import yaml

def cosine_sim(vec_a, vec_b):
    return np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))

# embed all sentences in batches
def embed_in_batches(model, all_sentences, prefix, batch_size=64):
    all_vecs=[]
    for start in range(0, len(all_sentences), batch_size):
        batch = all_sentences[start:start+batch_size]
        resp = ollama.embed(model=model, input=[prefix + sentence for sentence in batch])
        vecs = resp["embeddings"]
        all_vecs.extend(vecs)
    return np.array(all_vecs)

# Sementic chunker
def semantic_chunker(all_sentences, vecs, pages, file_name, threshold=0.6, min_chunk_size=300, max_chunk_size=1500):

    # chunks            each element is a chunk which is sementically similar
    # current_chunk     holds the growing chunk  (initialize with the first sentence)
    # current_vecs      holds the embeddings of the growing chunk (initialize with the first sentence embedding)
    chunks = []
    current_chunk, current_vecs, current_pages = all_sentences[0], [vecs[0]], [pages[0]]

    # for each sentence     
    for i in range(1, len(vecs)):   
        curr_sentence, curr_vec, curr_page = all_sentences[i], vecs[i], pages[i]

        # first check if the current chunk is below the min chunk size, if so add the new sentence directly
        if len(current_chunk) < min_chunk_size:
            current_chunk += "\n" + curr_sentence
            current_vecs.append(curr_vec)
            current_pages.append(curr_page)
            continue

        # if the current chunk is above min chunk size, time to evaluate if the curr_sentence belongs in this growing chunk

        # first get the embedding of the curr_sentence, and compare it to the average embedding of the current chunk    
        centroid = np.mean(current_vecs, axis=0)
        similarity_to_curr_chunk = cosine_sim(vecs[i], centroid)

        # if it is similar enough (and it will not exceed max chunk length), we add the curr_sentence onto the current_chunk
        if similarity_to_curr_chunk >= threshold and len(current_chunk + " " + curr_sentence) <= max_chunk_size:
            current_chunk += "\n" + curr_sentence
            current_vecs.append(curr_vec)
            current_pages.append(curr_page)

        # if the curr_sentence is not similar to the average chunk, we store the current_chunk into chunks and start a new growing chunk
        else:
            chunks.append({"source": file_name,
                           "text": current_chunk,
                           "page_start": current_pages[0],
                           "page_end": current_pages[-1]})
            current_chunk = curr_sentence
            current_vecs = [curr_vec]
            current_pages = [curr_page]

    chunks.append({"source": file_name,
                   "text": current_chunk,
                   "page_start": current_pages[0],
                   "page_end": current_pages[-1]})
    
    return chunks

def split_sentences(text, min_chars=40):
    # Break at sentence ends (. ! ?) and at line breaks (for bullet-point notes)
    pieces = re.split(r"(?<=[.!?])\s+|\n+", text)
    pieces = [p.strip() for p in pieces if p.strip()]
    #print(pieces)

    # Glue very short pieces (headings, tiny bullets) onto the next one
    merged, buf = [], ""
    for p in pieces:
        buf = f"{buf} {p}".strip()
        if len(buf) >= min_chars:
            merged.append(buf)
            buf = ""
    if buf:
        if merged:
            merged[-1] += " " + buf
        else:
            merged.append(buf)
    return merged

def clean_text(text):
    text = text.replace("\u200b", "")             # invisible Google Docs characters
    text = re.sub(r"[ \t]+\n", "\n", text)        # spaces at the end of lines
    text = re.sub(r"\n[ \t]+", "\n", text)        # spaces at the start of lines
    text = re.sub(r"(?m)^-\n", "- ", text)        # put a bullet dash back on the same line as its text
    text = re.sub(r"\n{3,}", "\n\n", text)        # at most one empty line in a row
    return text.strip()

def ocr(image, min_conf=70):
    # Read text from an image, keeping only words Tesseract is confident about
    data = pytesseract.image_to_data(image, output_type=Output.DICT)
    lines = {}                                              # (block, paragraph, line) -> words
    for word, conf, block, par, line in zip(data["text"], data["conf"], data["block_num"],
                                            data["par_num"], data["line_num"]):
        if float(conf) >= min_conf and any(c.isalnum() for c in word):
            lines.setdefault((block, par, line), []).append(word)
    return "\n".join(" ".join(words) for words in lines.values())

def read_page(doc, page, min_chars=50, min_image_size=150):
    text = page.get_text()

    if len(text.strip()) < min_chars:                       # scanned or image-only page
        pix = page.get_pixmap(dpi=300)
        return ocr(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))

    for img in page.get_images(full=True):
        info = doc.extract_image(img[0])
        if info["width"] < min_image_size or info["height"] < min_image_size:
            continue                                        # skip icons and bullets
        figure_text = ocr(Image.open(io.BytesIO(info["image"])).convert("RGB"))
        if figure_text:
            text += "\n[Text from figure]\n" + figure_text
    return text


def main():

    with open("config.yaml", "r") as file:
        config = yaml.safe_load(file)
    EMBED_MODEL = config["EMBED_MODEL"]
    vector_db_name = config["vector_db_name"]
    db_path = config["db_path"]
    notes_directory = config["notes_directory"]

    print("chunking documents...")
    all_chunks = []
    # Iterate over every pdf file in this directory
    for path in sorted(Path(notes_directory).glob("*.pdf")):
        doc = pymupdf.open(path)
        # split this file by page, and split each page into sentences, remembering the page of each sentence
        sentences, pages = [], []
        for page_no, page in enumerate(doc, start=1):
            for sentence in split_sentences(clean_text(read_page(doc, page))):
                sentences.append(sentence)
                pages.append(page_no)

        #embed all the senteces in this document, and then semantically chunk it
        vecs = embed_in_batches(EMBED_MODEL, sentences, "clustering: ")
        per_file_chunks = semantic_chunker(sentences, vecs, pages, path.name)
        #assert len(vecs) == len(per_file_chunks)

        # add this file's chunks onto the all_chunks
        all_chunks.extend(per_file_chunks)

    print("Embedding documents...")
    # create chromadb client
    client = chromadb.PersistentClient(path=db_path)

    # embed the chunks
    chunks = [chunk["text"] for chunk in all_chunks]
    chunk_vecs = embed_in_batches(EMBED_MODEL, chunks, prefix="search_document: ", batch_size=64)
    records = [{"id": i, "text": chunk, "vec": vec.tolist()} for i, (chunk, vec) in enumerate(zip(chunks, chunk_vecs))]

    # create collection (basically the table that stores the chunks and embeddings)
    collection = client.get_or_create_collection(
        name=vector_db_name,
        configuration={"hnsw": {"space": "cosine"}},    
    )
    # add chunks, embeddings and the ids
    collection.add(
        documents = chunks,
        embeddings = chunk_vecs,
        ids = [str(i + 1) for i in range(len(chunks))],
        metadatas=[{"source": c["source"],
                "page_start": c["page_start"],
                "page_end": c["page_end"]} for c in all_chunks]
    )

    # Human-readable copy of the chunks, for checking: data/<collection name>_chunks.txt
    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)            # create data/ if it doesn't exist
    output_file = output_dir / f"{vector_db_name}_chunks.txt"

    with open(output_file, "w", encoding="utf-8") as f:
        for i, c in enumerate(all_chunks, start=1):
            f.write(f"===== CHUNK {i} | {c['source']}, pages {c['page_start']}-{c['page_end']} "
                    f"({len(c['text'])} chars) =====\n{c['text']}\n\n")

    print(f"Chunks written to {output_file}")
    
if __name__ == "__main__":
    main()







