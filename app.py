
import os
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

load_dotenv()

app = FastAPI()

# Gemini API setup
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

# College data folder
DATA_FOLDER = Path("data")

# Load embedding model
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Read all college information files
college_documents = []

for file_path in DATA_FOLDER.glob("*.txt"):
    content = file_path.read_text(encoding="utf-8")

    if content.strip():
        college_documents.append({
            "filename": file_path.name,
            "content": content
        })

# Create FAISS index
if college_documents:
    embeddings = embedding_model.encode(
        [doc["content"] for doc in college_documents],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype="float32")

    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss_index.add(embeddings)
else:
    faiss_index = None


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/api/health")
def health():
    return {
        "status": "Gemini backend is running",
        "documents_loaded": len(college_documents)
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    try:
        question = request.question.strip()

        if not question:
            return {"answer": "Please enter a question."}

        # Search relevant college information
        relevant_context = ""

        if faiss_index is not None:
            question_embedding = embedding_model.encode(
                [question],
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            question_embedding = np.asarray(
                question_embedding,
                dtype="float32"
            )

            scores, indices = faiss_index.search(
                question_embedding, k=min(3, len(college_documents))
            )

            for index in indices[0]:
                if index >= 0:
                    doc = college_documents[index]
                    relevant_context += (
                        f"\nFile: {doc['filename']}\n"
                        f"{doc['content']}\n"
                    )

        # Send college information to Gemini
        prompt = f"""
You are the official AI assistant for P.T. Lee CNCET College.

Answer questions using the college information provided below.

Rules:
- Give accurate and helpful answers.
- Use the provided college information whenever relevant.
- Do not invent college details.
- If the requested information is unavailable, clearly say so.
- Answer in the language used by the student.
- Be polite and concise.

COLLEGE INFORMATION:
{relevant_context}

STUDENT QUESTION:
{question}
"""

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        return {"answer": response.text or "No answer was generated."}

    except Exception as e:
        return {"answer": f"Error: {str(e)}"}
