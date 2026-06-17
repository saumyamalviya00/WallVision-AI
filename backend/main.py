import os
import uuid
import logging
import shutil
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
from dotenv import load_dotenv

# Load environment variables from .env in this directory
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s"
)
logger = logging.getLogger(__name__)

# ── Directory setup ──────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
UPLOADS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Wallpaper Visualization API",
    description="AI-powered wallpaper visualization using agentic image editing",
    version="1.0.0",
)

# Allow frontend (served from any origin during dev) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve generated output images as static files
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

# Serve the frontend index.html at root
FRONTEND_DIR = BASE_DIR.parent / "frontend"


@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serve the frontend index.html."""
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return JSONResponse({"message": "WallVision API is running. Frontend not found."})


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    """Health check endpoint."""
    provider = os.environ.get("LLM_PROVIDER", "openai")
    return {
        "status": "ok",
        "provider": provider,
        "openai_configured": bool(os.environ.get("OPENAI_API_KEY")),
        "gemini_configured": bool(os.environ.get("GEMINI_API_KEY")),
    }


@app.post("/api/generate")
async def generate(
    room_image: UploadFile = File(..., description="Room photograph"),
    wallpaper_image: UploadFile = File(..., description="Wallpaper pattern image"),
    max_iterations: int = Form(default=2, description="Max agentic retry iterations (1–3)"),
    provider: str = Form(default=None, description="LLM provider: 'openai' or 'gemini'"),
):
    """
    Generate a wallpaper visualization.
    
    Accepts a room photo and a wallpaper pattern image.
    Returns the URL of the generated result image plus AI quality analysis.
    """
    # Validate iteration count
    max_iterations = max(1, min(3, max_iterations))

    # Save uploaded files to temp location
    session_id = uuid.uuid4().hex[:8]
    room_ext = Path(room_image.filename).suffix or ".png"
    wallpaper_ext = Path(wallpaper_image.filename).suffix or ".png"

    room_path = str(UPLOADS_DIR / f"{session_id}_room{room_ext}")
    wallpaper_path = str(UPLOADS_DIR / f"{session_id}_wallpaper{wallpaper_ext}")

    try:
        with open(room_path, "wb") as f:
            shutil.copyfileobj(room_image.file, f)
        with open(wallpaper_path, "wb") as f:
            shutil.copyfileobj(wallpaper_image.file, f)

        logger.info(f"[{session_id}] Uploaded: room={room_image.filename}, wallpaper={wallpaper_image.filename}")

        # Run the agentic workflow
        from core.workflow import run_agentic_workflow
        result = run_agentic_workflow(
            room_image=room_path,
            wallpaper_image=wallpaper_path,
            max_iterations=max_iterations,
            provider=provider,
        )

        # Build a URL the frontend can load
        output_filename = Path(result["output_path"]).name
        output_url = f"/outputs/{output_filename}"

        logger.info(f"[{session_id}] Done. score={result['score']}/10, iterations={result['iterations']}")

        return JSONResponse({
            "success": True,
            "output_url": output_url,
            "score": result["score"],
            "feedback": result["feedback"],
            "iterations": result["iterations"],
            "provider": result["provider"],
        })

    except Exception as e:
        logger.error(f"[{session_id}] Workflow error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        # Clean up uploaded temp files
        for p in [room_path, wallpaper_path]:
            try:
                Path(p).unlink(missing_ok=True)
            except Exception:
                pass
