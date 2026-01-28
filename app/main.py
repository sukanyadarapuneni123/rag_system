from fastapi import FastAPI, UploadFile, BackgroundTasks
import shutil
from app.ingestion import process_document
from app.retriever import retrieve
from app.llm import generate_answer
from app.schemas import QuestionRequest

app = FastAPI()

@app.post("/upload")
async def upload(file: UploadFile, background_tasks: BackgroundTasks):
    path = f"data/uploads/{file.filename}"
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    background_tasks.add_task(process_document, path)
    return {"message": "Document uploaded & processing started"}

@app.post("/ask")
def ask(q: QuestionRequest):
    docs = retrieve(q.question)
    return {"answer": generate_answer(docs, q.question)}
