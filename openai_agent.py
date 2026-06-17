import os
import base64
import logging
import re
import json
import requests
import openai
from PIL import Image as PILImage

logger = logging.getLogger(__name__)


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
    """
    import time
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.warning("OPENAI_API_KEY not set. Falling back to mock.")
        return _mock_fallback(room_image_path)

    output_path = f"generated_openai_{int(time.time())}.png"

    # ── Capture original dimensions to restore them after generation ──────────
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
            # ── [1] ROLE ──────────────────────────────────────────────────────────────────
            "You are a precision interior-design visualization compositor. "
            "Your only job is to digitally apply a wallpaper pattern onto the wall surfaces of a room photograph — "
            "nothing else in the image should change. "
            "You are a non-creative compositor: do NOT redesign, restyle, reimagine, or improve the room in any way.\n\n"

            # ── [2] INPUT CONTRACT ────────────────────────────────────────────────────────
            "INPUTS:\n"
            "  IMAGE 1 — The room photograph. This is the immutable ground truth. "
            "Every pixel that does not belong to a bare wall surface must appear identically in the output.\n"
            "  IMAGE 2 — The wallpaper pattern tile. This is a seamless, repeating texture. "
            "Apply ONLY this exact pattern to the wall. Do not invent, alter, or substitute any pattern.\n\n"

            # ── [3] WHAT MUST NEVER CHANGE (UNIVERSAL PRESERVATION RULES) ─────────────────
            "PRESERVATION RULES — zero tolerance for deviation:\n"
            "  P1. FURNITURE: every piece of furniture (sofas, chairs, beds, tables, shelves, wardrobes, etc.) "
            "must retain its exact shape, size, position, color, material, and surface texture.\n"
            "  P2. SOFT FURNISHINGS: cushions, pillows, throws, blankets, rugs, and curtains must keep their "
            "exact color, fabric texture, pattern, and physical arrangement.\n"
            "  P3. DECORATIVE OBJECTS: all decor items (plants, planters, pots, vases, candles, trays, lamps, "
            "pendant lights, picture frames, wall art, sculptures, books, clocks, etc.) must remain "
            "completely unchanged in appearance, position, and scale.\n"
            "  P4. ARCHITECTURAL ELEMENTS: floor (material, color, reflections), ceiling (color, texture, fixtures), "
            "windows, doors, door frames, skirting boards, cornices, columns, and any trim must be pixel-identical to the original.\n"
            "  P5. LIGHTING: all existing light sources, ambient light, direct highlights, cast shadows, and "
            "surface reflections on every non-wall element must be preserved exactly as-is.\n"
            "  P6. CAMERA & COMPOSITION: field of view, perspective, focal length, aspect ratio, framing, "
            "and crop must be identical to the input — do not zoom, pan, rotate, or reframe.\n\n"

            # ── [4] WALLPAPER APPLICATION RULES ──────────────────────────────────────────
            "WALLPAPER APPLICATION RULES — follow all of these for correct output:\n"
            "  W1. WALL DETECTION: identify all visible bare wall surfaces in the room photo (vertical flat surfaces "
            "typically bounded by the floor/skirting at the bottom, ceiling/cornice at the top, and corners or "
            "door/window frames at the sides). Apply the wallpaper ONLY to those regions.\n"
            "  W2. TILED PATTERN — NOT A MURAL: tile Image 2 as a small, repeating pattern across the full wall area. "
            "The wallpaper must repeat multiple times across the wall — it must NOT be scaled up to fill the "
            "entire wall as a single large mural or a single centered motif.\n"
            "  W3. REALISTIC SCALE: the pattern repeat size should be proportionally consistent with real wallpaper "
            "in a room (typically 25–60 cm per repeat at real-world scale). Preserve the wallpaper pattern's "
            "native proportions; do not stretch or distort the tile.\n"
            "  W4. PERSPECTIVE & GEOMETRY: if a wall is viewed at an angle, apply the correct perspective warp "
            "to the tiled pattern so it looks naturally adhered to the angled surface with correct vanishing points.\n"
            "  W5. LIGHTING INTEGRATION: the wallpaper must inherit the wall's existing light and shadow. "
            "Modulate the wallpaper texture by multiplying it with the wall's original luminance map — "
            "bright areas of the wall must make the wallpaper appear brighter; shadow areas must make it darker. "
            "The wallpaper must never appear uniformly or artificially lit.\n"
            "  W6. OCCLUSION RESPECT: any object that was in front of the wall in the original photo "
            "(furniture, plants, lamps, decor, etc.) must visually remain in front of the new wallpaper. "
            "The wallpaper must not bleed over, overwrite, or be visible through any foreground object.\n"
            "  W7. SHARP BOUNDARIES: the edge where the wallpaper meets any adjacent surface "
            "(ceiling, floor, corner, door frame, window frame, furniture edge) must be clean, sharp, and "
            "precisely aligned with the original boundary — no blurring, feathering, or misalignment.\n"
            "  W8. NON-WALL SURFACES: do NOT apply the wallpaper to ceilings, floors, furniture backs, "
            "shelving backs, door surfaces, window reveals, or any surface that is not a primary room wall.\n\n"

            # ── [5] HARD PROHIBITIONS ─────────────────────────────────────────────────────
            "PROHIBITED ACTIONS — any of these constitute a failed output:\n"
            "  ✗ Changing the color, texture, shape, or style of any furniture or decor item.\n"
            "  ✗ Adding any new objects, furniture, plants, props, or people not present in the original.\n"
            "  ✗ Removing or hiding any existing object that was visible in the original room.\n"
            "  ✗ Altering the room's interior design style, color scheme, or mood.\n"
            "  ✗ Applying the wallpaper as a mural or single large-scale graphic instead of a repeating tile.\n"
            "  ✗ Applying the wallpaper to any surface other than the bare wall.\n"
            "  ✗ Changing the image dimensions, aspect ratio, zoom level, or framing.\n"
            "  ✗ Altering the overall color temperature, exposure, brightness, or saturation of the image.\n"
            "  ✗ Smoothing, repainting, or altering any non-wall surface in any way.\n\n"

            # ── [6] OUTPUT CONTRACT ───────────────────────────────────────────────────────
            "OUTPUT CONTRACT:\n"
            "The output image must be photo-realistic and indistinguishable from an actual photograph of the same "
            "room after a professional wallpaper installer physically applied the pattern from Image 2 to the walls. "
            "Comparing the input room photo and the output side-by-side, the ONLY visible difference must be "
            "that the previously bare wall(s) now show the wallpaper pattern from Image 2 — "
            "with correct tiling, perspective, lighting, and occlusion. "
            "Every other element of the scene must be visually identical.\n\n"

            f"ADJUSTMENT NOTES (optional refinements only — must not override any rule above): {prompt_adjustments}"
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

        # ── Resize output back to exact original dimensions ────────────────────
        try:
            with PILImage.open(output_path) as _gen:
                gen_w, gen_h = _gen.size
                if (gen_w, gen_h) != (orig_width, orig_height):
                    logger.info(
                        f"Resizing output from {gen_w}x{gen_h} -> {orig_width}x{orig_height} (original dimensions)"
                    )
                    resized = _gen.resize((orig_width, orig_height), PILImage.LANCZOS)
                    resized.save(output_path)
        except Exception as _re:
            logger.warning(f"Could not resize output to original dimensions: {_re}")

        logger.info(f"OpenAI edit successful! Saved to {output_path}")
        return output_path

    except Exception as e:
        logger.error(f"OpenAI image edit failed: {e}")
        return _mock_fallback(room_image_path)


def evaluate_image(image_path: str) -> dict:
    """
    Evaluates the generated image using GPT-4o Vision via Chat Completions.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.warning("OPENAI_API_KEY not set. Returning mock evaluation.")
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
        client = openai.OpenAI(api_key=api_key)
        with open(image_path, "rb") as image_file:
            base64_image = base64.b64encode(image_file.read()).decode('utf-8')

        logger.info("Sending image to GPT-4o Vision for evaluation...")
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                        }
                    ]
                }
            ],
            max_tokens=500
        )
        text_response = response.choices[0].message.content
        match = re.search(r'\{.*\}', text_response, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        else:
            return {"score": 5, "feedback": f"Could not parse JSON. Raw: {text_response}", "retry": True}

    except Exception as e:
        logger.error(f"OpenAI evaluation failed: {e}")
        return {"score": 0, "feedback": str(e), "retry": True}


def _mock_fallback(room_image_path: str) -> str:
    import time
    import shutil
    output = f"generated_openai_mock_{int(time.time())}.jpg"
    shutil.copy(room_image_path, output)
    logger.info(f"Mock fallback: copied {room_image_path} to {output}")
    return output
