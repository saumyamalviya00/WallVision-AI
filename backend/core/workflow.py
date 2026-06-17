import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def run_agentic_workflow(
    room_image: str,
    wallpaper_image: str,
    max_iterations: int = 2,
    provider: str = None,
) -> dict:
    """
    The main agentic loop:
      1. Generate a wallpaper visualization image
      2. Evaluate the quality with an AI vision model
      3. If quality threshold not met and iterations remain, retry with feedback
    
    Returns a dict with:
      - output_path (str): absolute path to the final generated image
      - score (int): quality score out of 10
      - feedback (str): detailed evaluation feedback
      - iterations (int): number of iterations performed
      - provider (str): which LLM provider was used
    """
    if provider is None:
        provider = os.environ.get("LLM_PROVIDER", "openai").lower()

    logger.info(f"Starting agentic wallpaper workflow | provider={provider.upper()} | max_iterations={max_iterations}")

    # Route to the correct provider module
    if provider == "openai":
        from agents.openai_agent import generate_image, evaluate_image
    elif provider == "gemini":
        from agents.gemini_agent import generate_image, evaluate_image
    else:
        logger.error(f"Unknown LLM_PROVIDER: '{provider}'. Must be 'openai' or 'gemini'.")
        raise ValueError(f"Unknown provider: {provider}")

    current_adjustments = "Standard wallpaper application — preserve all lighting and shadows precisely."
    final_result = None
    last_score = 0
    last_feedback = ""

    for iteration in range(1, max_iterations + 1):
        logger.info(f"--- Iteration {iteration}/{max_iterations} ---")

        # Step 1: Generate
        generated_path = generate_image(room_image, wallpaper_image, prompt_adjustments=current_adjustments)
        if not generated_path or not Path(generated_path).exists():
            logger.error("Image generation returned no valid output path.")
            break

        # Step 2: Evaluate
        evaluation = evaluate_image(generated_path)
        last_score = evaluation.get("score", 0)
        last_feedback = evaluation.get("feedback", "")
        logger.info(f"Evaluation: score={last_score}/10 | retry={evaluation.get('retry')}")
        logger.info(f"Feedback: {last_feedback}")

        final_result = generated_path

        # Step 3: Decide if done
        if not evaluation.get("retry") or iteration == max_iterations:
            logger.info(f"Workflow complete after {iteration} iteration(s). Final score: {last_score}/10")
            return {
                "output_path": final_result,
                "score": last_score,
                "feedback": last_feedback,
                "iterations": iteration,
                "provider": provider,
            }

        # Step 4: Feed evaluation back for next iteration
        logger.info("Quality below threshold — retrying with evaluation feedback...")
        current_adjustments = (
            f"PREVIOUS ATTEMPT FEEDBACK (score {last_score}/10): {last_feedback}. "
            "Please specifically correct the issues mentioned above."
        )

    return {
        "output_path": final_result,
        "score": last_score,
        "feedback": last_feedback,
        "iterations": max_iterations,
        "provider": provider,
    }
