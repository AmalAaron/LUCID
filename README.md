# LUCID

**Many Documents. One Intelligence.**

LUCID is a local-first document intelligence app. Upload PDFs or Word documents, generate structured study notes, and chat with your files using a local Ollama model (with optional Gemini for summarisation).

![LUCID](frontend/logo.png)

## Features

- **Document upload** — PDF and DOCX (guest mode: one PDF)
- **Academic-style summarisation** — textbook-like study notes, not raw bullet dumps
- **Document chat** — ask questions and get context-aware answers
- **Sessions & history** — multiple chats, rename/delete, document management
- **Guest mode** — try without an account (limited)
- **Registered accounts** — multi-document support and persistent history
- **Light / dark theme** — preference saved across pages
- **Local-first** — chat runs on Ollama; optional Gemini for summaries

## Project structure

```
LUCID/
├── backend/
│   ├── main.py                 # Flask API
│   ├── document_chat_ai.py     # Chat / Q&A via Ollama
│   ├── summarise_ai.py         # Summarisation (Gemini → Ollama fallback)
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── index.html              # Main app
│   ├── profile.html
│   ├── settings.html
│   └── logo.png
├── .gitignore
└── README.md
```

## Requirements

- **Python 3.10+**
- **[Ollama](https://ollama.com/)** running locally (for chat and fallback summarisation)
- Optional: **Google Gemini API key** (for primary summarisation)

### Recommended Ollama model

```bash
ollama pull qwen2.5:3b
```

You can change the model with the `OLLAMA_MODEL` environment variable.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/LUCID.git
cd LUCID
```

### 2. Backend

```bash
cd backend
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` if you want Gemini:

```env
GEMINI_API_KEY=your_key_here
OLLAMA_MODEL=qwen2.5:3b
```

Start the API:

```bash
python main.py
```

Backend runs at **http://127.0.0.1:5000**

Health check: http://127.0.0.1:5000/health

### 3. Frontend

Serve the `frontend` folder with any static server, for example:

```bash
# From project root
cd frontend
python -m http.server 5500
```

Open **http://127.0.0.1:5500** in your browser.

> The frontend is configured to call `http://127.0.0.1:5000`. Keep the backend running while you use the UI.

## Usage

1. **Continue as guest** or **sign up / log in**
2. Drop a PDF (or Word if signed in) onto the upload zone
3. Click **Summarise** for study notes, or type a question and send
4. Use **History** to reopen past chats and manage documents

### Guest limits

- One PDF only
- One processing quota (sign in to continue)

### Signed-in benefits

- Multiple PDFs and Word documents
- Persistent chat history
- Full session management

## API overview

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/auth/register` | Create account |
| POST | `/auth/login` | Log in |
| GET | `/auth/me` | Current user |
| POST | `/auth/logout` | Log out |
| GET | `/sessions` | List sessions |
| POST | `/sessions` | Create session |
| GET/PATCH/DELETE | `/sessions/<id>` | Get / rename / delete |
| POST | `/extract` | Upload + summarise or chat |
| POST | `/cancel/<process_id>` | Cancel processing |
| GET | `/guest/status` | Guest quota status |
| POST | `/guest/cleanup` | Clear guest data |

Auth: `Authorization: Bearer <token>` for users, or `X-Guest-ID: <uuid>` for guests.

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL` | `qwen2.5:3b` | Local chat / fallback model |
| `GEMINI_API_KEY` | — | Enables Gemini summarisation |
| `GEMINI_MODEL` | `gemini-2.0-flash-lite` | Gemini model name |
| `GOOGLE_API_KEY` | — | Alternative name for Gemini key |

## Notes

- Runtime data (users, sessions, uploads) is stored under `backend/lucid_data/` and is **gitignored**.
- Do not commit `.env` or API keys.
- CORS is open for local development (`origins: "*"`). Tighten this for production.
- Summarisation tries Gemini first when a key is present, then falls back to Ollama.

## License

This project is provided as-is for personal and educational use. Add a license file if you plan to redistribute.

---

**LUCID** — Many Documents. One Intelligence.
