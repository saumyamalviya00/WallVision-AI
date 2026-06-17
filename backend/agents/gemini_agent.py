import os
import logging
import re  #Regex matching
import json
import time
import shutil #copy file
from pathlib import Path  #Handle folders

logger = logging.getLogger(__name__)

OUTPUTS_DIR = Path(__file__).parent.parent / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)


def generate_image(room_image_path: str, wallpaper_image_path: str, prompt_adjustments: str = "") -> str:
    """
    Gemini-based image generation.
    Note: Real pixel-level image editing requires gpt-image-1 (OpenAI).
    This provider uses Gemini for text description only and falls back to a copy.
    Use provider=openai for production quality results.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    output_filename = f"result_gemini_{int(time.time())}.png"
    output_path = str(OUTPUTS_DIR / output_filename)

    if api_key:
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel("gemini-2.5-flash")
            prompt = (
                "Describe in detail how the wallpaper pattern from Image 2 would look when applied "
                f"to the walls of the room in Image 1. {prompt_adjustments}"
            )
            logger.info("Gemini generation (text description only — pixel output is a copy)...")
            response = model.generate_content(prompt)
            logger.info(f"Gemini note: {response.text[:200]}")
        except Exception as e:
            logger.error(f"Gemini generation failed: {e}")

    # Fallback: copy room image as placeholder
    shutil.copy(room_image_path, output_path)
    logger.info(f"Gemini pixel generation not available. Saved placeholder to {output_path}")
    return output_path


def evaluate_image(image_path: str) -> dict:
    """
    Evaluates the generated image using Gemini 2.5 Flash Vision.
    Returns a dict with: score (1-10), feedback (str), retry (bool).
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        logger.warning("GEMINI_API_KEY not set. Returning mock evaluation.")
        return {"score": 8, "feedback": "Mock evaluation — API key not configured.", "retry": False}

    prompt = """
    You are an expert interior design QA agent evaluating an AI-generated image where a wallpaper 
    has been digitally applied to the walls of a room photograph.

    Evaluate on: realism, tiling accuracy, perspective, lighting integration, occlusion, preservation.

    Return ONLY valid JSON (no markdown, no code blocks):
    {
        "score": <int 1-10>,
        "feedback": "<detailed feedback covering each criterion>",
        "retry": <true if score < 7, false otherwise>
    }
    """

    try:
        import google.generativeai as genai
        from PIL import Image
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.5-flash")
        img = Image.open(image_path)

        logger.info("Sending image to Gemini 2.5 Flash Vision for evaluation...")
        response = model.generate_content([prompt, img])
        text_response = response.text

        match = re.search(r'\{.*\}', text_response, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        else:
            return {"score": 5, "feedback": f"Could not parse response: {text_response}", "retry": True}

    except Exception as e:
        logger.error(f"Gemini evaluation failed: {e}")
        return {"score": 0, "feedback": str(e), "retry": False}
