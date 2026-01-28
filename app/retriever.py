import faiss, pickle
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def retrieve(query, k=3):
    index = faiss.read_index("vector_store/index.faiss")
    chunks = pickle.load(open("vector_store/chunks.pkl", "rb"))

    q_emb = model.encode([query])
    _, ids = index.search(q_emb, k)

    return [chunks[i] for i in ids[0]]
