import os
import logging
import re
import json
import google.generativeai as genai

logger = logging.getLogger(__name__)


def generate_image(room_image_path: str, wallpaper_image_path: str, prompt_adjustments: str = "") -> str:
    """
    Attempts to generate a wallpaper visualization using Gemini.
    Falls back to a mock copy if generation is unavailable.
    Note: Real image-to-image generation requires the Gemini native client (google.genai)
    or a paid tier for imagen-3. This uses gemini-2.5-flash to describe the result,
    and falls back to mock for actual pixel output.
    """
    import time
    import shutil
    api_key = os.environ.get("GEMINI_API_KEY")
    output_path = f"generated_gemini_{int(time.time())}.jpg"

    if api_key:
        try:
            genai.configure(api_key=api_key)
            # Try Imagen 3 for generation (requires billing-enabled project)
            model = genai.GenerativeModel("gemini-2.5-flash")
            prompt = (
                "Describe in detail how a wallpaper pattern would look when applied "
                f"to the walls of a room image. {prompt_adjustments}"
            )
            logger.info("Attempting Gemini generation (mock pixel output, real LLM description)...")
            response = model.generate_content(prompt)
            logger.info(f"Gemini generation note: {response.text[:200]}")
        except Exception as e:
            logger.error(f"Gemini generation failed: {e}")

    # Fallback: copy room image as placeholder
    shutil.copy(room_image_path, output_path)
    logger.info(f"Gemini pixel generation not available. Saved mock to {output_path}")
    return output_path


def evaluate_image(image_path: str) -> dict:
    """
    Evaluates the generated image using Gemini 2.5 Flash Vision.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        logger.warning("GEMINI_API_KEY not set. Returning mock evaluation.")
        return {"score": 8, "feedback": "Mock: key not set.", "retry": False}

    prompt = """
    You are an expert interior design QA agent. You are evaluating an image where a specific wallpaper 
    has been digitally applied to the walls of a room.
    
    Please evaluate the image and return a JSON response with the following format:
    {
        "score": <int 1-10>,
        "feedback": "<detailed feedback on lighting, alignment, occlusion, and realism>",
        "retry": <boolean: true if score is less than 7, false otherwise>
    }
    
    Only output valid JSON with no markdown or code blocks.
    """

    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.5-flash")

        from PIL import Image
        img = Image.open(image_path)

        logger.info("Sending image to Gemini 2.5 Flash Vision for evaluation...")
        response = model.generate_content([prompt, img])
        text_response = response.text

        match = re.search(r'\{.*\}', text_response, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        else:
            return {"score": 5, "feedback": f"Could not parse JSON. Raw: {text_response}", "retry": True}

    except Exception as e:
        logger.error(f"Gemini evaluation failed: {e}")
        return {"score": 0, "feedback": str(e), "retry": True}
