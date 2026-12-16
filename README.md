# Project Aegis

**AI-assisted misinformation detection.** Aegis checks text claims, images, videos and audio against the open web and fact-checking sources, watches social platforms for rumours that are spreading, and teaches people _why_ something is false — through a web app, a chatbot and a browser extension.

Built for Mumbai Hacks.

- **Web app:** https://mumbai-hacks-jbbr-u5g4.vercel.app
- **API:** https://harshilforworks-mumbaihacks-backend.hf.space (`/health`, `/docs`)

> The backend runs on a free Hugging Face Space and sleeps when idle. The first request after a quiet period can take up to a minute while it wakes up.

## Contents

- [The problem](#the-problem)
- [What it does](#what-it-does)
- [Architecture](#architecture)
- [How verification works](#how-verification-works)
- [The agent pipeline](#the-agent-pipeline)
- [Browser extension](#browser-extension)
- [API reference](#api-reference)
- [Tech stack](#tech-stack)
- [Repository layout](#repository-layout)
- [Running locally](#running-locally)
- [Configuration](#configuration)
- [Deployment](#deployment)

## The problem

Misinformation now arrives as text, edited screenshots, recycled photos, clipped video and cloned voices. Fact-checkers can't keep up, and ordinary readers rarely have the tools or the habits to check a claim before they share it. Aegis tackles three gaps:

1. **Checking is slow and manual.** Aegis automates the checks a careful person would do: reverse-search the image, find the original source, look up fact-checkers, compare dates and places.
2. **Rumours spread before they're debunked.** Aegis scans social platforms for trending claims, verifies them, and stores the results so they can be shown (and matched) in real time.
3. **Debunking doesn't build resilience.** Aegis explains the manipulation technique behind each false claim and offers short learning modules, so people get better at spotting it themselves.

## What it does

| Capability                | Details                                                                                                                                                                                          |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Verify text**           | A three-phase check: a quick Gemini baseline, a search over curated fact-checking sites, then a final Gemini synthesis that reasons over both.                                                   |
| **Verify images**         | Gemini Vision looks for AI generation and manipulation, then a reverse image search and an evidence check test whether the claimed context holds up.                                             |
| **Verify video**          | Pulls key frames (one every 4 seconds), analyses them with Gemini Vision and reverse image search. Handles uploads, YouTube links (via the YouTube Data API) and other platforms (via `yt-dlp`). |
| **Detect deepfake audio** | A Hugging Face audio-classification model flags synthetic speech in uploaded audio.                                                                                                              |
| **Chatbot**               | One input box that accepts text, images, video, audio and links. An LLM works out what you sent and routes it to the right verifier. Chat history is saved per account.                          |
| **Voice input**           | Speech-to-text so claims can be spoken.                                                                                                                                                          |
| **Live rumours feed**     | Debunked posts from the agent pipeline, pushed to the browser over a WebSocket fed by MongoDB change streams.                                                                                    |
| **Learning modules**      | Gemini-generated lessons on spotting red flags, judging source credibility and recognising manipulation techniques, plus contextual lessons tied to a specific debunked claim. Cached in Redis.  |
| **Accounts and Pro plan** | Signup and login, saved chat sessions, and Razorpay subscriptions with webhook handling.                                                                                                         |
| **Browser extension**     | Watches what you search for and warns you when it resembles a known rumour.                                                                                                                      |
| **Trend-scanning agents** | Scan Reddit, Threads, X/Twitter, Telegram and PTI Fact Check, extract claims, verify them and write explanations.                                                                                |

## Architecture

```
  Reddit · Threads · X/Twitter · Telegram · PTI Fact Check
                          │
                          ▼
              agent/  (Google agents SDK)
      scan  ──►  extract claims  ──►  verify  ──►  explain
                          │
                          ▼
                   MongoDB (debunk posts)  ◄───────────────┐
                          │  change stream                 │
                          ▼                                │
   ┌───────────────  backend/  (FastAPI)  ────────────────┐│
   │  /verify/*  /chatbot/*  /chat/*  /educational/*      ││
   │  /auth/*  /subscriptions/*  /mongodb/*  /ws          ││
   └──────┬───────────┬──────────────┬───────────┬────────┘│
          │           │              │           │         │
      Gemini     SerpAPI +      Cloudinary   Upstash    Razorpay
   (text/vision)  Google CSE    (media)      Redis     (payments)
          ▲
          │ HTTPS + WebSocket
   ┌──────┴──────────────┐          ┌──────────────────────┐
   │ frontend/ (React)   │          │ chrome-extension/    │
   │ Vercel              │          │ similarity lookup    │
   └─────────────────────┘          └──────────────────────┘
```

The web app and the extension only talk to the backend. The agent pipeline writes to MongoDB, and the backend reads from it, so scanning and serving are fully decoupled.

## How verification works

Each verifier follows the same principle: **don't trust a single model answer.** A model gives a first opinion, independent evidence is gathered, and the final verdict is only as strong as that evidence.

### Text claims

`backend/services/text_fact_checker.py`

1. **Baseline.** Gemini reads the claim with no external data and returns a quick judgement.
2. **Evidence.** A Google Custom Search engine restricted to fact-checking sites finds existing fact-checks of the same claim, and Gemini analyses what those results say.
3. **Synthesis.** A final Gemini pass reasons over _both_ the baseline and the search evidence and produces the verdict, summary and sources.

### Images

`backend/services/image_verifier.py`

1. **Vision pass.** Gemini Vision inspects the image itself for signs of AI generation, deepfakes or editing.
2. **Reverse image search.** SerpAPI finds where else the image appears, and when.
3. **Structured analysis.** Gemini compares the claim (context, date, place) against the evidence and returns a structured verdict.
4. **Evidence gating.** A "true" verdict is _downgraded to "uncertain"_ unless there are at least two independent, reputable domains supporting it and a validator check passes. A false verdict from the vision pass or from a contradicting source is kept. This stops a confident-sounding model from rubber-stamping a claim with thin evidence.

### Video

`backend/services/video_verifier.py`

1. The video is obtained from an upload, a YouTube link (YouTube Data API v3) or another platform (`yt-dlp`, with a direct-download attempt first for unknown hosts).
2. Key frames are extracted with OpenCV, one every 4 seconds.
3. Frames go through Gemini Vision and the image verifier's reverse-search pipeline, and the results are combined into one verdict.

### Audio

`backend/services/deepfake_checker.py` runs the `mo-thecreator/Deepfake-audio-detection` model through Hugging Face `transformers`. It supports `.mp3 .wav .m4a .flac .ogg` and runs on GPU if available, otherwise CPU. In the chatbot, audio is routed here and Gemini writes up the result in plain language.

### The chatbot router

`backend/services/input_processor.py` uses Gemini to classify whatever the user sent (text claim, image, video, audio, link, or a mix), pull out the claim, context and date, and choose the verification type. `POST /chatbot/verify` then calls the matching verifier, so users never have to pick a mode.

### Verdicts

Verifiers return one of `true`, `false` or `uncertain` (or `error`), with a confidence level, reasoning and the sources used. `uncertain` is a deliberate, common outcome; Aegis prefers saying "can't confirm" over guessing.

## The agent pipeline

`agent/` is a separate multi-agent system that finds rumours before users ask about them. It uses a small in-house agent and orchestrator layer (`agent/trend_scanner/google_agents.py`) on top of `google-generativeai` and Gemini.

```
Trend Scanner  ──►  Claim Verifier  ──►  Explanation Agent  ──►  MongoDB
 (find posts,        (fact-check,          (why it's false,
  extract claims)     verdict)              how to spot it)
          ▲
          └── Orchestrator Agent coordinates every step
```

| Agent                 | Location                                                           | Job                                                                                                         |
| --------------------- | ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| **Orchestrator**      | `agent/orchestrator_agent.py`                                      | Runs the whole pipeline, batches work, combines results, writes to MongoDB.                                 |
| **Trend scanner**     | `agent/trend_scanner/`                                             | Scans platforms in parallel and uses Gemini to turn posts into structured claims with a risk level.         |
| **Claim verifier**    | `agent/claim_verifier/`                                            | Fact-checks extracted claims with Google Custom Search and Gemini, and verifies attached images and videos. |
| **Explanation agent** | `agent/explanation_agent/`                                         | Writes the human-readable debunk: what's false, why, and which manipulation technique was used.             |
| **PTI scraper**       | `agent/pti_scraper_agent_v3.py`, `agent/pti_fact_check_scraper.py` | Pulls published fact-checks from PTI Fact Check as a trusted source.                                        |

**Platform scanners** (`agent/trend_scanner/tools/`):

| Platform    | Method                                                               |
| ----------- | -------------------------------------------------------------------- |
| Reddit      | Reddit API (PRAW) over a configurable list of subreddits             |
| Threads     | Playwright-driven scraper over configurable profiles                 |
| X / Twitter | Cookie-authenticated scraper with a cookie-health monitor            |
| Telegram    | Telegram (Telethon) over configurable channels                       |
| YouTube     | Caption extractor, so spoken claims in videos can be checked as text |

Risk levels used throughout: **HIGH** (likely misinformation, viral deepfakes, conspiracy theories), **MEDIUM** (unverified, no sources), **LOW** (factual, satire or opinion).

More detail lives in [`agent/README.md`](agent/README.md), [`agent/ORCHESTRATOR_README.md`](agent/ORCHESTRATOR_README.md) and [`agent/MEDIA_VERIFICATION_INTEGRATION.md`](agent/MEDIA_VERIFICATION_INTEGRATION.md).

## Browser extension

`chrome-extension/` — **Aegis Rumour Alert**, Manifest V3.

- A content script watches search boxes, debounced by 500 ms and only for queries of 3+ characters.
- The background worker calls `GET /mongodb/search-similar`, which compares the query against stored debunked claims using **TF-IDF cosine similarity** (default threshold 0.6).
- Matches appear as an in-page alert linking back to the full explanation in the web app. Results are cached per query to avoid repeat calls.

## API reference

Interactive docs are at `/docs` on any running backend.

| Group         | Endpoints                                                                                                                                                                             |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Verification  | `POST /verify/text` · `POST /verify/image` · `POST /verify/video` · `POST /chatbot/verify` · `POST /speech-to-text`                                                                   |
| Rumours       | `GET /mongodb/recent-posts` · `GET /mongodb/search-similar` · `WS /ws`                                                                                                                |
| Chat          | `GET/POST /chat/sessions` · `GET /chat/messages/{session_id}` · `POST /chat/messages`                                                                                                 |
| Learning      | `GET /educational/modules` · `GET /educational/modules/{id}` · `POST /educational/contextual-learning` · `POST /educational/clear-cache` · `GET /educational/cache-status`            |
| Auth          | `POST /auth/signup` · `POST /auth/login` · `GET /auth/me`                                                                                                                             |
| Subscriptions | `GET/POST /subscriptions/plans` · `GET /subscriptions/config` · `POST /subscriptions/create` · `GET /subscriptions/status` · `POST /subscriptions/cancel` · `POST /webhooks/razorpay` |
| Health        | `GET /` · `GET /health`                                                                                                                                                               |

## Tech stack

| Layer               | Technology                                                                                                            |
| ------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Frontend            | React 19, Vite 7, Tailwind CSS 4, React Router 7, Framer Motion, Three.js / React Three Fiber, Rive, Axios            |
| Backend             | Python, FastAPI, WebSockets, OpenCV, `yt-dlp`, scikit-learn (TF-IDF), PyTorch + `transformers` (audio)                |
| AI                  | Google Gemini (text and vision), Hugging Face audio deepfake model, custom multi-agent layer on `google-generativeai` |
| Search and evidence | SerpAPI (reverse image search), Google Custom Search (fact-check sites), YouTube Data API v3                          |
| Data                | MongoDB (posts, chats, subscriptions, change streams), Upstash Redis (module cache), Cloudinary (media)               |
| Payments            | Razorpay                                                                                                              |
| Scraping            | PRAW, Playwright, Telethon, `newspaper3k`, BeautifulSoup                                                              |
| Hosting             | Vercel (frontend), Hugging Face Spaces / Docker (backend)                                                             |

## Repository layout

```
.
├── frontend/            React app: pages for Home, Verify (chatbot), Modules, Login, Signup, Subscription
│   └── src/
│       ├── pages/       Auth, Home, Modules, Subscription, Verify
│       ├── components/  Rumour cards/sidebar, module cards, hero, modals
│       ├── hooks/       useWebSocket, useRumoursFeed
│       └── services/    api.js (backend client)
├── backend/             FastAPI service (main.py) and Dockerfile for Hugging Face Spaces
│   └── services/        image/video/text verifiers, deepfake checker, input router,
│                        educational generator, MongoDB, WebSocket, Razorpay, YouTube
├── agent/               Multi-agent pipeline (scanner, verifier, explainer, orchestrator, PTI scraper)
├── chrome-extension/    Aegis Rumour Alert (Manifest V3)
└── README.md
```

## Running locally

You need Python 3.13 (the agent runs on 3.8+), Node 20.19+ (required by Vite 7) and a MongoDB database.

### 1. Backend

```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # every variable is documented there
SERVICE_PORT=8000 python main.py
```

`SERVICE_PORT` defaults to `7860` (what Hugging Face expects). The frontend and extension default to `http://localhost:8000`, so use `8000` locally.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev                   # http://localhost:5173
```

### 3. Browser extension

1. Open `chrome://extensions` and turn on **Developer mode**.
2. **Load unpacked** and choose `chrome-extension/`.
3. By default it uses `http://localhost:8000` and opens `http://localhost:5173`. There is no settings screen. To point it at the deployed app, open the service-worker console (`chrome://extensions` → _Inspect views_) and run:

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
cp .env.example .env
python run_google_agents_pipeline.py            # full orchestrated run
python trend_scanner_agent.py                   # scanning only
python pti_scraper_agent_v3.py --max-items 5    # PTI fact-check scraper
```

The X/Twitter, Threads and Telegram scanners need your own logged-in session cookies or API credentials; see the integration sections of [`agent/README.md`](agent/README.md). Cookie files are git-ignored. Never commit them.

## Configuration

| Where           | Variables                                                                                                                                                                                                      |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `backend/.env`  | Gemini key and model; Google Custom Search key and engine ID; SerpAPI key; MongoDB connection string; Cloudinary; Upstash Redis; Razorpay; `CORS_ORIGINS`. See [`backend/.env.example`](backend/.env.example). |
| `agent/.env`    | Gemini; Reddit, Telegram and Mongo credentials; Google Fact Check / Custom Search. See [`agent/.env.example`](agent/.env.example).                                                                             |
| `frontend/.env` | `VITE_API_BASE_URL` (default `http://127.0.0.1:8000`), `VITE_WS_URL`, `VITE_RAZORPAY_KEY_ID`, `VITE_PRO_PLAN_ID`, plus optional hero and animation asset URLs.                                                 |

A single Gemini key can serve both the backend and the agent.

## Deployment

| Piece    | Host                                         | How it deploys                                                                                                                                          |
| -------- | -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Frontend | **Vercel** (Vite, root directory `frontend`) | Automatic on every push to `main`. Only `VITE_API_BASE_URL` is needed in the Vercel project.                                                            |
| Backend  | **Hugging Face Space** (Docker, port 7860)   | **Manual.** Pushing to GitHub does _not_ update it. Build from `backend/Dockerfile` and set the variables from `backend/.env.example` as Space secrets. |
| Agent    | Not deployed                                 | Run locally or on a schedule you control.                                                                                                               |

- **CORS:** the backend allows local dev servers and the production Vercel URL by default. For another domain, set `CORS_ORIGINS` (comma-separated).
- **Branch previews:** Vercel builds every branch, and any branch without a `frontend/` folder shows a failed preview. This is harmless.
- **Secrets:** all keys are environment variables. Mark them _Sensitive_ in Vercel and Hugging Face.
