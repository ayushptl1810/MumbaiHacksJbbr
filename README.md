# Project Aegis

AI-assisted misinformation detection, built for Mumbai Hacks. Aegis verifies text claims, images and videos (including deepfake audio), tracks trending rumours across social platforms, and explains *why* something is false through an educational module — via a web app and a browser extension.

- **Web app:** https://mumbai-hacks-jbbr-u5g4.vercel.app
- **API:** `https://harshilforworks-mumbaihacks-backend.hf.space` (`/health`, `/docs`)

> The backend runs on a free Hugging Face Space and goes to sleep when idle. The first request after a while can take a minute while it wakes up.

## What it does

| Capability | Where |
|---|---|
| Verify an **image** (reverse image search + Gemini analysis) | `POST /verify/image` |
| Verify a **video** (frame extraction, yt-dlp for links, YouTube checks) | `POST /verify/video` |
| Verify a **text claim** (Google Custom Search fact-check sources + Gemini) | `POST /verify/text` |
| **Chatbot** that accepts text, images, video, audio and links, and keeps chat history. Audio is also checked for deepfakes. | `POST /chatbot/verify`, `/chat/*` |
| **Speech-to-text** for voice input (Google Speech-to-Text) | `POST /speech-to-text` |
| **Rumours feed**, updated live over WebSocket | `GET /mongodb/recent-posts`, `/ws` |
| **Educational modules** generated for debunked claims | `/educational/*` |
| Accounts and **Pro subscriptions** (Razorpay) | `/auth/*`, `/subscriptions/*` |
| **Browser extension** that alerts you when a search matches a known rumour | `chrome-extension/` |
| **Agent pipeline** that scans Reddit / Threads / X / Telegram / PTI, fact-checks and explains trending claims | `agent/` |

## How it fits together

```
 Reddit · Threads · X · Telegram · PTI
              │
        agent/ pipeline ──► MongoDB ◄──────────┐
   (scan → verify → explain)                   │
                                               │
 frontend/ (React + Vite, Vercel) ──HTTPS/WS──► backend/ (FastAPI, HF Space)
 chrome-extension/ ───────────────HTTPS──────►   ├─ Gemini · SerpAPI · Google Search
                                                 ├─ Cloudinary · Upstash Redis
                                                 └─ Razorpay
```

## Repository layout

| Folder | What's in it |
|---|---|
| [`frontend/`](frontend) | React 19 + Vite + Tailwind web app (chatbot, rumours feed, learning modules, auth, subscription) |
| [`backend/`](backend) | FastAPI service: verification pipelines, chat, WebSocket feed, auth, payments. Has a `Dockerfile` for Hugging Face Spaces |
| [`agent/`](agent) | Multi-agent pipeline (Google agents SDK): trend scanner, claim verifier, explanation agent, orchestrator, PTI fact-check scraper. See [`agent/README.md`](agent/README.md) |
| [`chrome-extension/`](chrome-extension) | "Aegis Rumour Alert" Manifest V3 extension |

## Running locally

You need Python 3.13 (the agent works on 3.8+), a recent Node (Vite 7 needs 20.19+), and a MongoDB database.

### 1. Backend

```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # fill in the keys — every variable is documented there
SERVICE_PORT=8000 python main.py
```

`SERVICE_PORT` defaults to `7860` (what Hugging Face expects). The frontend and extension default to `http://localhost:8000`, so use `8000` locally or point them elsewhere with the settings below. Interactive docs are at `/docs`.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev                     # http://localhost:5173
```

Optional `frontend/.env`:

| Variable | Purpose |
|---|---|
| `VITE_API_BASE_URL` | Backend URL (default `http://127.0.0.1:8000`) |
| `VITE_WS_URL` | WebSocket URL (default: derived from the API URL) |
| `VITE_RAZORPAY_KEY_ID`, `VITE_PRO_PLAN_ID` | Subscription checkout |
| `VITE_GLTF_MODEL_PATH`, `VITE_RIVE_FILE_URL`, `VITE_SPLINE_SCENE_URL` | Hero / animation assets |

### 3. Browser extension

1. Open `chrome://extensions` and enable **Developer mode**.
2. **Load unpacked** → select `chrome-extension/`.
3. By default it talks to `http://localhost:8000` and opens `http://localhost:5173`. There is no settings screen; to point it at the deployed app, open the extension's service-worker console (`chrome://extensions` → *Inspect views*) and run:

```js
chrome.storage.sync.set({
  apiBaseUrl: "https://harshilforworks-mumbaihacks-backend.hf.space",
  frontendBaseUrl: "https://mumbai-hacks-jbbr-u5g4.vercel.app",
});
```

### 4. Agent pipeline

```bash
cd agent
pip install -r requirements.txt && playwright install chromium
cp .env.example .env            # Gemini, Reddit, Mongo, … see agent/README.md
python run_google_agents_pipeline.py          # full orchestrated run
python trend_scanner_agent.py                 # scanning only
python pti_scraper_agent_v3.py --max-items 5  # PTI fact-check scraper
```

The Twitter/X, Threads and Telegram scanners need your own logged-in session cookies or API credentials — see the integration sections in [`agent/README.md`](agent/README.md). Cookie files are git-ignored; never commit them.

## Deployment

| Piece | Host | How it deploys |
|---|---|---|
| Frontend | **Vercel** (project `mumbai-hacks-jbbr-u5g4`, framework: Vite, root: `frontend`) | Automatic on every push to `main`. Set `VITE_API_BASE_URL` in the Vercel project. |
| Backend | **Hugging Face Space** (Docker, port 7860) | **Manual** — pushing to GitHub does *not* update it. Build from `backend/Dockerfile` and set the env vars from `backend/.env.example` as Space secrets. |
| Agent | Not deployed | Run it locally or on a schedule you control. |

Notes:

- **CORS:** the backend allows `localhost` dev servers and the production Vercel URL by default. For another domain set `CORS_ORIGINS` (comma-separated) on the backend.
- **Branch previews:** Vercel builds every branch. Branches without a `frontend/` folder (for example `ai-agent`, `harshil-agents`) show a failed preview build; this is harmless.
- **Secrets:** all keys live in environment variables, never in the repo. Mark them *Sensitive* in Vercel / Hugging Face.

## Security notes

- The agent's web scraper blocks requests to private, loopback and link-local addresses (SSRF guard) and re-checks every redirect. DNS rebinding is a known remaining gap; put an egress proxy in front if you run the agent on untrusted input.
- If session cookies for X/Twitter or YouTube were ever committed to this repo's history, treat them as compromised and rotate them.

## Team and history

Built by Ayush Patel (frontend, backend, verification pipeline, extension), Harshil Bhanushali (agent pipeline and social scanners) and Aishwarya (PTI fact-check scraper). This repository consolidates the earlier `MumbaiHacks`, `hack2skill-genai` and agent branches, so the full commit history of all of them is preserved here.
