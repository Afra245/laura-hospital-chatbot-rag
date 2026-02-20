# LAURA - Local Assistant for Unified Responsive Aid

Hospital AI chatbot that answers patient questions using **only** hospital data. Built with RAG (Retrieval Augmented Generation) to prevent hallucination.

---

## Project Structure

```
laurarag/
├── backend/                 # FastAPI + LangChain + FAISS
│   ├── app/
│   │   ├── main.py          # API endpoints
│   │   ├── config.py        # Settings
│   │   ├── rag.py           # RAG engine
│   │   └── prompts.py       # LAURA system prompt
│   └── requirements.txt
├── frontend/                # React (Vite)
│   ├── src/
│   │   ├── App.jsx
│   │   └── App.css
│   └── package.json
├── hospital_data/           # Mock hospital documents
│   ├── doctors.txt
│   ├── departments.txt
│   ├── policies.txt
│   ├── insurance.txt
│   ├── lab_tests.txt
│   ├── rooms_charges.txt
│   ├── emergency.txt
│   ├── pharmacy.txt
│   ├── appointment_process.txt
│   └── discharge_procedure.txt
├── scripts/
│   └── build_embeddings.py  # Create FAISS index
├── faiss_index/             # Generated (run build script)
└── .env                     # GOOGLE_API_KEY or OPENAI_API_KEY
```

---

## Installation

### 1. Backend (Python 3.10+)

```bash
cd laurarag
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Backend dependencies
pip install -r backend/requirements.txt
```

### 2. Frontend

```bash
cd frontend
npm install
```

### 3. Environment

```bash
# Copy and edit
cp .env.example .env
```

In `.env`:
```
GOOGLE_API_KEY=your_gemini_api_key
# OR for OpenAI:
# LLM_PROVIDER=openai
# OPENAI_API_KEY=your_openai_key
```

---

## How to Run

### Step 1: Build the vector database (run once)

```bash
cd laurarag
source venv/bin/activate
python scripts/build_embeddings.py
```

### Step 2: Start the backend

```bash
cd laurarag
source venv/bin/activate
cd backend && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Step 3: Start the frontend

```bash
cd frontend
npm run dev
```

Open **http://localhost:3000**

---

## Example Questions to Test

- What are the visiting hours?
- Who is the cardiologist and when is OPD?
- How do I book an appointment?
- What insurance do you accept?
- What are the lab timings?
- How much does a private room cost?
- What is the discharge procedure?
- Is there 24/7 emergency service?
- When does the pharmacy open?
- Which departments do you have?

**Medical advice (LAURA refuses):**
- What does my fever mean? What medicine should I take?
- Can you diagnose my chest pain?
- Should I take aspirin for my headache?

---

## Tech Stack

| Component    | Technology                    |
|-------------|-------------------------------|
| Frontend    | React.js (Vite)               |
| Backend     | Python FastAPI                |
| LLM         | Gemini API / OpenAI (config)  |
| Embeddings  | sentence-transformers (all-MiniLM-L6-v2) |
| Vector DB   | FAISS                         |
| RAG         | LangChain                     |
| Documents   | LangChain loaders (txt, pdf, docx) |

---

## API

**POST /chat**

Request:
```json
{
  "question": "What are the visiting hours?",
  "chat_history": []
}
```

Response:
```json
{
  "response": "General Wards: 4:00 PM - 6:00 PM (2 visitors per patient)...",
  "timestamp": "2025-02-15T12:00:00.000Z"
}
```

