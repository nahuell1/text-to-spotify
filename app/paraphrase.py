"""Optional text variants; never send Spotify metadata to an AI provider."""
import logging
import os
import re
from typing import List

import requests
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# Application configuration
PARAPHRASE_PROVIDER = os.getenv("PARAPHRASE_PROVIDER", "none").lower()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")


def generate_paraphrases(text: str, n: int = 3) -> List[str]:
    """
    Generate paraphrases using Ollama or OpenAI, with specific guidance for song-friendly phrases.

    Args:
        text: The text to paraphrase
        n: Number of paraphrases to generate

    Returns:
        List of paraphrased texts, or the original text if paraphrasing fails
    """


    # If text is very short, just return it without paraphrasing
    if len(text.split()) <= 3:
        logger.info(f"Text is too short, skipping paraphrasing")
        return [text]

    # Calculate original text length for prompt constraints
    original_word_count = len(text.split())
    min_words = max(3, original_word_count - 2)
    max_words = original_word_count + 2

    prompt = (
        f"Generate {n} different ways to express the same sentiment as this text. "
        f"Each paraphrase should express the same meaning, but with different wording. "
        f"These will be used to create a Spotify playlist where song titles will be matched to words/phrases, "
        f"so use common words and phrases that might appear in song titles.\n\n"
        f"Original text: {text}\n\n"
        f"Requirements:\n"
        f"- Return ONLY the paraphrases, one per line, with no numbering, explanations, or other text\n"
        f"- Each paraphrase MUST be similar in length to the original ({original_word_count} words)\n"
        f"- Each paraphrase should have between {min_words} and {max_words} words\n"
        f"- Keep the same emotional tone and meaning\n"
        f"- Use natural, everyday language\n"
        f"- Use words and phrases commonly found in song titles like 'love', 'heart', 'baby', etc.\n"
        f"- Maintain the same level of formality\n"
        f"- Each paraphrase should be a complete, grammatically correct sentence\n"
        f"- Vary the structure and vocabulary across the different paraphrases\n"
        f"- Include some phrases like 'I want', 'you are', 'love is', etc. that are common in songs\n"
    )

    fallback_variations = [text]
    if PARAPHRASE_PROVIDER == "ollama":
        return _generate_paraphrases_ollama(prompt, text, n, fallback_variations)
    elif PARAPHRASE_PROVIDER == "openai" and OPENAI_API_KEY:
        return _generate_paraphrases_openai(prompt, text, n, fallback_variations)
    else:
        logger.info(f"No paraphrasing provider configured, using original text")
        return [text]

def _generate_paraphrases_ollama(prompt: str, text: str, n: int, fallbacks: List[str]) -> List[str]:
    """
    Generate paraphrases using Ollama.

    Args:
        prompt: The prompt to send to Ollama
        text: The original text (for logging)
        n: Number of paraphrases to generate
        fallbacks: Fallback paraphrases if generation fails

    Returns:
        List of paraphrased texts, or fallbacks if generation fails
    """
    logger.info(f"Using Ollama for paraphrasing with model: {OLLAMA_MODEL}")
    try:
        logger.debug(f"Sending request to Ollama at: {OLLAMA_BASE_URL}")
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "temperature": 0.8,
                "top_p": 0.95,
                "timeout": 20000  # 20 seconds timeout
            },
            timeout=30
        )
        response.raise_for_status()
        result = response.json()
        raw = result.get("response", "").strip()
        logger.debug(f"Ollama raw response length: {len(raw)} chars")

        return _extract_paraphrases(raw, n, fallbacks)
    except Exception:
        logger.error(f"Ollama paraphrasing failed")
        return fallbacks[:n]

def _generate_paraphrases_openai(prompt: str, text: str, n: int, fallbacks: List[str]) -> List[str]:
    """
    Generate paraphrases using OpenAI.

    Args:
        prompt: The prompt to send to OpenAI
        text: The original text (for logging)
        n: Number of paraphrases to generate
        fallbacks: Fallback paraphrases if generation fails

    Returns:
        List of paraphrased texts, or fallbacks if generation fails
    """
    logger.info(f"Using OpenAI for paraphrasing with model: {OPENAI_MODEL}")
    try:
        from openai import OpenAI
        logger.debug(f"Sending request to OpenAI")

        completion = OpenAI(api_key=OPENAI_API_KEY, timeout=20, max_retries=0).chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that generates natural, conversational paraphrases while maintaining the original meaning and emotional tone. Your paraphrases should use words and phrases commonly found in song titles to help with matching. Return ONLY the paraphrases, one per line, with no numbering, explanations, or other text."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=256,
            temperature=0.8,
            top_p=0.95,
            timeout=20
        )

        content = completion.choices[0].message.content
        logger.debug(f"OpenAI response length: {len(content)} chars")

        return _extract_paraphrases(content, n, fallbacks)
    except Exception:
        logger.error(f"OpenAI paraphrasing failed")
        return fallbacks[:n]

def _extract_paraphrases(raw_text: str, n: int, fallbacks: List[str]) -> List[str]:
    """
    Extract and clean paraphrases from raw API response text.

    Args:
        raw_text: Raw text response from API
        n: Maximum number of paraphrases to return
        fallbacks: Fallback paraphrases if extraction fails

    Returns:
        List of cleaned and filtered paraphrases
    """
    lines = [line.strip() for line in raw_text.split("\n") if line.strip()]
    logger.debug(f"Extracted {len(lines)} raw lines from response")

    # Remove duplicates and clean lines
    seen = set()
    unique_lines = []

    for line in lines:
        # Clean up any numbering or bullet points
        clean_line = re.sub(r'^[\d\-\.\*]+\s*', '', line).strip()

        # Skip lines that look like instructions or explanations
        if any(word in clean_line.lower() for word in ["variation", "paraphrase", "original text", "here are", "example"]):
            continue

        if clean_line and clean_line not in seen:
            unique_lines.append(clean_line)
            seen.add(clean_line)

    logger.debug(f"Final unique paraphrases: {len(unique_lines)}")
    return unique_lines[:n] if unique_lines else fallbacks[:n]
