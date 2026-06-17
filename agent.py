import os
import logging
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_agentic_workflow(room_image: str, wallpaper_image: str, max_iterations: int = 3):
    """
    The main agent loop:
    1. Generate image using the configured LLM provider
    2. Evaluate the image using the same provider
    3. Loop if quality threshold not met
    """
    provider = os.environ.get("LLM_PROVIDER", "gemini").lower()
    logger.info(f"Starting Agentic Wallpaper Workflow with provider: {provider.upper()}")

    # Route to the correct provider module
    if provider == "openai":
        from openai_agent import generate_image, evaluate_image
    elif provider == "gemini":
        from gemini_agent import generate_image, evaluate_image
    else:
        logger.error(f"Unknown LLM_PROVIDER: '{provider}'. Please set it to 'openai' or 'gemini' in .env")
        return None

    current_adjustments = "Standard wallpaper application, preserve lighting and shadows."

    for iteration in range(1, max_iterations + 1):
        logger.info(f"\n--- Iteration {iteration}/{max_iterations} ---")

        # Step 1: Generate image
        generated_path = generate_image(room_image, wallpaper_image, prompt_adjustments=current_adjustments)

        # Step 2: Evaluate the output
        evaluation = evaluate_image(generated_path)
        logger.info(f"Evaluation Score: {evaluation.get('score')}/10")
        logger.info(f"Feedback: {evaluation.get('feedback')}")

        if not evaluation.get("retry") or iteration == max_iterations:
            logger.info("\nAgent workflow completed successfully!")
            logger.info(f"Final output image: {generated_path}")
            return generated_path

        # Step 3: Feed evaluation back into next generation
        logger.info("Output did not meet quality threshold. Retrying with feedback...")
        current_adjustments = (
            f"Previous attempt failed. Feedback: {evaluation.get('feedback')}. Please correct these issues."
        )

    return None


if __name__ == "__main__":
    import sys

    # Use real PNG files if they exist, otherwise fall back to generated mocks
    room_image = "Copy of living room_6.png"
    wallpaper_image = "wallpaper.png"

    if not Path(room_image).exists():
        logger.warning(f"'{room_image}' not found. Creating a mock room image.")
        from PIL import Image as PILImage
        PILImage.new('RGB', (512, 512), color=(200, 180, 160)).save(room_image)

    if not Path(wallpaper_image).exists():
        logger.warning(f"'{wallpaper_image}' not found. Creating a mock wallpaper image.")
        from PIL import Image as PILImage
        PILImage.new('RGB', (512, 512), color=(100, 149, 237)).save(wallpaper_image)

    logger.info(f"Room image   : {room_image}")
    logger.info(f"Wallpaper    : {wallpaper_image}")

    run_agentic_workflow(room_image, wallpaper_image)
