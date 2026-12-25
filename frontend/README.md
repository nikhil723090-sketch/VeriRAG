# VeriRAG frontend

Responsive React client for the FastAPI service in the project root. It supports verified answers, retrieval-only search, source previews and citations, live backend health, retrieval mode and top-k controls, recent questions, and document upload when the backend enables uploads.

## Run locally

Use Node.js 20.19+ (or 22.12+) and npm. From this folder:

```powershell
npm.cmd install
Copy-Item .env.example .env
npm.cmd run dev
```

Start the API in a second terminal from the project root:

```powershell
python -m uvicorn main:app --reload --env-file .env --host 127.0.0.1 --port 8000
```

Open `http://localhost:5173`. The default API URL is `http://127.0.0.1:8000`; override it with `VITE_VERIRAG_API_URL` in `.env`. The backend already allows the Vite origin on port 5173.

To build static production files, run `npm.cmd run build`. The output is written to `dist/`.

Answer generation needs an LLM provider key configured for the backend. Without it, the UI still runs retrieval and clearly shows the retrieved passages with an explanation that generation is not configured. Uploads remain disabled until `VERIRAG_ALLOW_UPLOADS=true` is set on the backend.
