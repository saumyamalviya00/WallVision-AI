import os
import base64
import logging
import re
import json
import time
import requests
import openai
from pathlib import Path
from PIL import Image as PILImage

logger = logging.getLogger(__name__)

OUTPUTS_DIR = Path(__file__).parent.parent / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)


def _get_api_size(width: int, height: int) -> str:
    """
    Maps original image dimensions to the closest aspect ratio supported by gpt-image-1.
    Supported sizes: '1024x1024' (square), '1536x1024' (landscape), '1024x1536' (portrait).
    """
    ratio = width / height
    if ratio > 1.2:
        return "1536x1024"   # landscape
    elif ratio < 0.83:
        return "1024x1536"   # portrait
    else:
        return "1024x1024"   # square-ish


def generate_image(room_image_path: str, wallpaper_image_path: str, prompt_adjustments: str = "") -> str:
    """
    Generates a wallpaper visualization using OpenAI's gpt-image-1 image edit API.
    Passes both the room image and wallpaper image so the model composites them.
    Returns the absolute path to the generated output image.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.warning("OPENAI_API_KEY not set. Falling back to mock.")
        return _mock_fallback(room_image_path)

    output_filename = f"result_{int(time.time())}.png"
    output_path = str(OUTPUTS_DIR / output_filename)

    # Capture original dimensions to restore them after generation
    try:
        with PILImage.open(room_image_path) as _orig:
            orig_width, orig_height = _orig.size
    except Exception as _e:
        logger.warning(f"Could not read image dimensions: {_e}. Defaulting to 1024x1024.")
        orig_width, orig_height = 1024, 1024

    api_size = _get_api_size(orig_width, orig_height)
    logger.info(f"Original image: {orig_width}x{orig_height}px -> API size: {api_size}")

    try:
        client = openai.OpenAI(api_key=api_key)
        prompt = (
            "The wallpaper image is a wallpaper roll pattern, NOT a style reference. Use it as an exact repeating tile texture. Never recreate, redesign, reinterpret, or generate a new version of the pattern.\n\n"
            # [1] ROLE
            "You are a precision interior-design visualization compositor. "
            "Your only job is to digitally apply a wallpaper pattern onto the wall surfaces of a room photograph — "
            "nothing else in the image should change. "
            "You are a non-creative compositor: do NOT redesign, restyle, reimagine, or improve the room in any way.\n\n"

            # [2] INPUT CONTRACT
            "INPUTS:\n"
            "  IMAGE 1 — The room photograph. This is the immutable ground truth. "
            "Every pixel that does not belong to a bare wall surface must appear identically in the output.\n"
            "  IMAGE 2 — The wallpaper pattern tile. This is a seamless, repeating texture. "
            "Apply ONLY this exact pattern to the wall. Do not invent, alter, or substitute any pattern.\n\n"

            # [3] PRESERVATION RULES
            "PRESERVATION RULES — zero tolerance for deviation:\n"
            "  P1. FURNITURE: every piece of furniture must retain its exact shape, size, position, color, material, and texture.\n"
            "  P2. SOFT FURNISHINGS: cushions, pillows, throws, blankets, rugs, and curtains must keep their exact appearance.\n"
            "  P3. DECORATIVE OBJECTS: all decor items must remain completely unchanged in appearance, position, and scale.\n"
            "  P4. ARCHITECTURAL ELEMENTS: floor, ceiling, windows, doors, frames, skirting boards must be pixel-identical.\n"
            "  P5. LIGHTING: all existing light sources, shadows, and reflections on non-wall elements must be preserved.\n"
            "  P6. CAMERA & COMPOSITION: field of view, perspective, aspect ratio, and framing must be identical.\n\n"

            # [4] WALLPAPER APPLICATION RULES
            "WALLPAPER APPLICATION RULES:\n"
            "  W1. WALL DETECTION: identify all visible bare wall surfaces and apply the wallpaper ONLY to those regions.\n"
            "  W2. TILED PATTERN: tile Image 2 as a small, repeating pattern — NOT a single mural or centered motif.\n"
            "  W3. REALISTIC SCALE: pattern repeat should be proportionally consistent with real wallpaper (25–60 cm per repeat).\n"
            "  W4. PERSPECTIVE: apply correct perspective warp for angled walls with proper vanishing points.\n"
            "  W5. LIGHTING INTEGRATION: wallpaper must inherit the wall's existing light and shadow — not uniformly lit.\n"
            "  W6. OCCLUSION RESPECT: any object in front of the wall must visually remain in front of the new wallpaper.\n"
            "  W7. SHARP BOUNDARIES: edges where wallpaper meets other surfaces must be clean and precisely aligned.\n"
            "  W8. NON-WALL SURFACES: do NOT apply wallpaper to ceilings, floors, furniture, doors, or window reveals.\n\n"

            # [4.5] STRICT WALL SEGMENTATION AND BOUNDARY CONTROL (CRITICAL)
            "STRICT BOUNDARY DETECTION IS THE HIGHEST PRIORITY AFTER WALLPAPER APPLICATION.\n\n"

            "The wallpaper must ONLY appear on valid wall surfaces. Every non-wall surface must remain completely unchanged.\n\n"

            "BOUNDARY RULES:\n\n"

            "B1. CEILINGS:\n"
            "  - Never apply wallpaper to any ceiling surface.\n"
            "  - Wallpaper must stop exactly at the wall-ceiling boundary.\n"
            "  - Ceiling color, texture, lighting, and appearance must remain unchanged.\n\n"

            "B2. WINDOWS:\n"
            "  - Never apply wallpaper to window glass, window frames, window trims, window sills, or window reveals.\n"
            "  - Never apply wallpaper to any outdoor scenery visible through windows.\n"
            "  - Wallpaper must terminate precisely at window boundaries.\n"
            "  - No wallpaper may appear beyond the window opening.\n\n"

            "B3. DOORS:\n"
            "  - Never apply wallpaper to doors, door frames, trims, handles, hinges, or glass door panels.\n"
            "  - Wallpaper must stop exactly at door boundaries.\n\n"

            "B4. FLOORS:\n"
            "  - Never apply wallpaper to floors, tiles, carpets, rugs, skirting boards, baseboards, or floor moldings.\n"
            "  - Wallpaper must stop exactly at the wall-floor intersection.\n\n"

            "B5. FURNITURE AND OBJECTS:\n"
            "  - Furniture, plants, lighting fixtures, tables, chairs, artwork, decorations, curtains, and all room objects must remain completely unchanged.\n"
            "  - Wallpaper must remain behind all foreground objects.\n"
            "  - Objects must correctly occlude the wallpaper.\n\n"

            "B6. WALL DETECTION:\n"
            "  - Identify only genuine wall surfaces suitable for wallpaper installation.\n"
            "  - Detect wall boundaries with maximum precision.\n"
            "  - Exclude ceilings, floors, windows, doors, trims, moldings, columns, beams, openings, and architectural details.\n"
            "  - If a region is ambiguous, do NOT apply wallpaper to that region.\n\n"

            "B7. WALLPAPER CONTAINMENT:\n"
            "  - Wallpaper must never leak outside the detected wall area.\n"
            "  - Wallpaper must never cross architectural boundaries.\n"
            "  - Wallpaper must never continue through windows, glass surfaces, or door openings.\n"
            "  - Wallpaper must never spill onto adjacent non-wall surfaces.\n\n"

            "B8. PERSPECTIVE AND ALIGNMENT:\n"
            "  - Wallpaper must follow the exact geometry and perspective of each wall plane.\n"
            "  - Pattern scale must remain consistent across all visible wall surfaces.\n"
            "  - Wallpaper edges must align perfectly with architectural boundaries.\n\n"

            "B9. PRESERVATION OF ROOM STRUCTURE:\n"
            "  - Preserve the exact room geometry.\n"
            "  - Preserve camera position, framing, composition, field of view, and perspective.\n"
            "  - Preserve all lighting, shadows, reflections, and highlights outside the wallpapered wall areas.\n\n"

            "B10. FAILURE CONDITIONS:\n"
            "  The result is considered incorrect if any of the following occur:\n"
            "  - Wallpaper appears on the ceiling.\n"
            "  - Wallpaper appears on floors, rugs, or carpets.\n"
            "  - Wallpaper appears on doors or door frames.\n"
            "  - Wallpaper appears on windows or window frames.\n"
            "  - Wallpaper appears outside the room through windows.\n"
            "  - Wallpaper extends beyond wall boundaries.\n"
            "  - Wallpaper leaks onto furniture or decor.\n"
            "  - Wallpaper crosses architectural edges.\n"
            "  - Wallpaper modifies any non-wall surface.\n\n"

            "Generate the result exactly as a professional installer would apply wallpaper in the real room. The wallpaper must be perfectly constrained within valid wall surfaces and must not affect any other part of the image.\n\n"

            # [5] HARD PROHIBITIONS
            "PROHIBITED ACTIONS:\n"
            "  X Changing any furniture or decor item's color, texture, shape, or style.\n"
            "  X Adding any new objects not present in the original room.\n"
            "  X Removing any existing object visible in the original.\n"
            "  X Applying wallpaper as a mural or single large-scale graphic.\n"
            "  X Applying wallpaper to any non-wall surface.\n"
            "  X Changing image dimensions, aspect ratio, zoom level, or framing.\n"
            "  X Altering the overall color temperature, exposure, or brightness.\n\n"
            "  X Applying wallpaper to ceilings.\n"
            "  X Applying wallpaper to windows, glass, or outdoor scenery.\n"
            "  X Applying wallpaper to doors, trims, moldings, or architectural details.\n"
            "  X Applying wallpaper to floors, rugs, carpets, or baseboards.\n"
            "  X Wallpaper extending beyond wall boundaries.\n"
            "  X Wallpaper leaking onto furniture, decor, or foreground objects.\n"
            "  X Wallpaper appearing outside the room through windows.\n"
            "  X Modifying any non-wall surface.\n\n"

            # [6] OUTPUT CONTRACT
            "OUTPUT CONTRACT:\n"
            "The output must be photo-realistic and indistinguishable from an actual photograph of the same room "
            "after a professional wallpaper installer physically applied the pattern. "
            "The ONLY visible difference must be that bare walls now show the wallpaper pattern — "
            "with correct tiling, perspective, lighting, and occlusion.\n\n"

            f"ADJUSTMENT NOTES (optional refinements only): {prompt_adjustments}"
        )

        logger.info("Sending room + wallpaper images to OpenAI gpt-image-1 edit API...")
        room_file = open(room_image_path, "rb")
        wallpaper_file = open(wallpaper_image_path, "rb")
        try:
            response = client.images.edit(
                model="gpt-image-1",
                image=[room_file, wallpaper_file],
                prompt=prompt,
                size=api_size,
            )
        finally:
            room_file.close()
            wallpaper_file.close()

        image_data = response.data[0]
        if hasattr(image_data, 'b64_json') and image_data.b64_json:
            img_bytes = base64.b64decode(image_data.b64_json)
            with open(output_path, 'wb') as f:
                f.write(img_bytes)
        elif hasattr(image_data, 'url') and image_data.url:
            img_bytes = requests.get(image_data.url).content
            with open(output_path, 'wb') as f:
                f.write(img_bytes)
        else:
            raise ValueError("No image data in response")

        # Resize output back to exact original dimensions
        try:
            with PILImage.open(output_path) as _gen:
                gen_w, gen_h = _gen.size
                if (gen_w, gen_h) != (orig_width, orig_height):
                    logger.info(f"Resizing output from {gen_w}x{gen_h} -> {orig_width}x{orig_height}")
                    resized = _gen.resize((orig_width, orig_height), PILImage.LANCZOS)
                    resized.save(output_path)
        except Exception as _re:
            logger.warning(f"Could not resize output: {_re}")

        logger.info(f"OpenAI edit successful! Saved to {output_path}")
        return output_path

    except Exception as e:
        logger.error(f"OpenAI image edit failed: {e}")
        return _mock_fallback(room_image_path)


def evaluate_image(image_path: str) -> dict:
    """
    Evaluates the generated image using GPT-4o Vision.
    Returns a dict with: score (1-10), feedback (str), retry (bool).
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.warning("OPENAI_API_KEY not set. Returning mock evaluation.")
        return {"score": 8, "feedback": "Mock evaluation — API key not configured.", "retry": False}

    prompt = """
    You are an expert interior design QA agent evaluating an AI-generated image where a wallpaper 
    has been digitally applied to the walls of a room photograph.

    Evaluate the image on these criteria:
    - Realism: does it look like a real photograph?
    - Tiling accuracy: is the wallpaper correctly tiled (not stretched as a mural)?
    - Perspective: does the wallpaper follow the wall's perspective correctly?
    - Lighting: does the wallpaper inherit the wall's natural lighting and shadows?
    - Occlusion: do objects in front of the wall correctly appear in front of the wallpaper?
    - Preservation: is all furniture, decor, and non-wall surfaces unchanged?

    Return ONLY valid JSON (no markdown, no code blocks):
    {
        "score": <int 1-10>,
        "feedback": "<detailed feedback covering each criterion>",
        "retry": <true if score < 7, false otherwise>
    }
    """

    try:
        client = openai.OpenAI(api_key=api_key)
        with open(image_path, "rb") as image_file:
            base64_image = base64.b64encode(image_file.read()).decode('utf-8')

        logger.info("Sending image to GPT-4o Vision for quality evaluation...")
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{base64_image}"}
                        }
                    ]
                }
            ],
            max_tokens=600
        )
        text_response = response.choices[0].message.content
        match = re.search(r'\{.*\}', text_response, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        else:
            return {"score": 5, "feedback": f"Could not parse response: {text_response}", "retry": True}

    except Exception as e:
        logger.error(f"OpenAI evaluation failed: {e}")
        return {"score": 0, "feedback": str(e), "retry": False}


def _mock_fallback(room_image_path: str) -> str:
    """Fallback: copies the room image as a placeholder output."""
    import shutil
    output_filename = f"result_mock_{int(time.time())}.png"
    output_path = str(OUTPUTS_DIR / output_filename)
    shutil.copy(room_image_path, output_path)
    logger.info(f"Mock fallback: copied {room_image_path} to {output_path}")
    return output_path
