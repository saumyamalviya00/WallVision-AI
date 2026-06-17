# WallVision — AI Wallpaper Visualization System

Upload a room photo + wallpaper pattern. The AI agent applies the wallpaper to your walls with photorealistic precision and evaluates the result.

## Project Structure

```
wallpaper-visualization-system/
├── backend/
│   ├── main.py                 # FastAPI server (API routes)
│   ├── core/
│   │   └── workflow.py         # Agentic loop: generate → evaluate → retry
│   ├── agents/
│   │   ├── openai_agent.py     # OpenAI gpt-image-1 + GPT-4o evaluation
│   │   └── gemini_agent.py     # Gemini provider (text-only fallback)
│   ├── uploads/                # Temp files (auto-cleaned after request)
│   ├── outputs/                # Generated result images (persisted)
│   ├── requirements.txt
│   └── .env                    # Your API keys (copy from .env.example)
│
├── frontend/
│   └── index.html              # Single-page UI (no build step needed)`
│
└── README.md
```

## Quick Start

### 1. Set Up Backend

```bash
cd backend

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Configure API keys
copy .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 2. Start the Backend Server

```bash
cd backend
uvicorn main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`  
API docs at `http://localhost:8000/docs`

### 3. Open the Frontend

Simply open `frontend/index.html` in your browser. No build step required.

```
# Windows
start frontend\index.html

# macOS
open frontend/index.html
```

## How It Works

1. **Upload** your room photo and wallpaper pattern
2. Click **Generate** — the frontend sends both images to the FastAPI backend
3. The **agentic workflow** runs:
   - Calls `gpt-image-1` to apply the wallpaper to the room walls
   - Calls `GPT-4o Vision` to evaluate realism (score 1–10)
   - If score < 7 and iterations remain, retries with specific feedback
4. The **result image** and **AI analysis** are displayed side-by-side

## Configuration

| Variable         | Description                                      | Required |
|-----------------|--------------------------------------------------|----------|
| `OPENAI_API_KEY` | OpenAI API key for gpt-image-1 and GPT-4o       | Yes      |
| `GEMINI_API_KEY` | Google Gemini API key (optional fallback)        | No       |
| `LLM_PROVIDER`   | `openai` (default) or `gemini`                  | No       |

## API Endpoints

| Method | Path            | Description                          |
|--------|-----------------|--------------------------------------|
| GET    | `/api/health`   | Health check + API key status        |
| POST   | `/api/generate` | Generate wallpaper visualization     |
| GET    | `/outputs/{fn}` | Serve generated result images        |
