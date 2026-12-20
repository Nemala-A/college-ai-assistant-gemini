
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from pydantic import BaseModel

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

DATA_FOLDER = Path(__file__).resolve().parent / "data"

college_documents = []

for file_path in DATA_FOLDER.glob("*.txt"):
    content = file_path.read_text(encoding="utf-8")
    if content.strip():
        college_documents.append(
            f"FILE: {file_path.name}\n{content}"
        )

college_context = "\n\n".join(college_documents)


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "P.T. Lee CNCET College AI Backend"}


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

        if client is None:
            return {"answer": "Gemini API key is not configured."}

        prompt = f"""
You are the official AI assistant for P.T. Lee CNCET College.

Answer using the college information below.
Do not invent college details.
If information is unavailable, clearly say so.
Reply in the language used by the student.
Be polite and concise.

COLLEGE INFORMATION:
{college_context}

STUDENT QUESTION:
{question}
"""

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        return {
            "answer": response.text or "No answer was generated."
        }

    except Exception as e:
        return {"answer": f"Error: {str(e)}"}
