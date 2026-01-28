from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import faiss, os, pickle

model = SentenceTransformer("all-MiniLM-L6-v2")

INDEX_PATH = "vector_store/index.faiss"
CHUNKS_PATH = "vector_store/chunks.pkl"

def extract_text(path):
    if path.endswith(".pdf"):
        reader = PdfReader(path)
        return " ".join(p.extract_text() or "" for p in reader.pages)
    else:
        return open(path, "r", encoding="utf-8").read()

def chunk_text(text, size=500, overlap=100):
    words = text.split()
    return [
        " ".join(words[i:i+size])
        for i in range(0, len(words), size - overlap)
    ]

def process_document(path):
    text = extract_text(path)
    chunks = chunk_text(text)
    embeddings = model.encode(chunks)

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    pickle.dump(chunks, open(CHUNKS_PATH, "wb"))
