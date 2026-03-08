"""
Multi-step reasoning agent.

Loop per question:
  PLAN → RETRIEVE → EVALUATE → (SEARCH) → (CALCULATE) → SYNTHESIZE → CITE

API calls per message: 3 (plan+translate, evaluate, synthesize)
"""
import json
import os
import time
from typing import Optional

import google.generativeai as genai
from dotenv import load_dotenv

from src.tools.rag_search import rag_search
from src.tools.web_search import web_search
from src.tools.calculator import calculator
from src import memory as mem

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-2.5-flash"


# ---------------------------------------------------------------------------
# Low-level Gemini call with retry
# ---------------------------------------------------------------------------

def _ask(system: str, user: str, retries: int = 3) -> str:
    model = genai.GenerativeModel(model_name=MODEL, system_instruction=system)
    for attempt in range(retries):
        try:
            response = model.generate_content(user)
            return response.text.strip()
        except Exception as e:
            msg = str(e)
            if "429" in msg and attempt < retries - 1:
                wait = 60 * (attempt + 1)  # 60s, 120s
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("Gemini API failed after retries")


# ---------------------------------------------------------------------------
# Agent steps
# ---------------------------------------------------------------------------

def _step_plan_and_translate(question: str) -> tuple:
    """Single API call: detect language, translate if needed, and plan sub-questions."""
    system = (
        "You are a financial research assistant. Do two things:\n"
        "1. If the question is not in English, translate it to English.\n"
        "2. Break the (translated) question into 2-3 focused sub-questions for document search.\n"
        "Return ONLY a JSON object with two keys:\n"
        '  "translated": "<English version of the question>",\n'
        '  "sub_questions": ["<sub-q1>", "<sub-q2>", ...]\n'
        "No extra text."
    )
    raw = _ask(system, question)
    try:
        # Strip markdown code fences if present
        clean = raw.strip().strip("```json").strip("```").strip()
        data = json.loads(clean)
        translated = data.get("translated", question)
        sub_qs = data.get("sub_questions", [translated])
        if not isinstance(sub_qs, list) or not sub_qs:
            sub_qs = [translated]
        return translated, [str(q) for q in sub_qs]
    except (json.JSONDecodeError, AttributeError):
        return question, [question]


def _step_retrieve(sub_questions: list) -> list:
    all_chunks = []
    seen_ids = set()
    for q in sub_questions:
        chunks = rag_search(q)
        for chunk in chunks:
            key = (chunk["filename"], chunk["page"])
            if key not in seen_ids:
                seen_ids.add(key)
                all_chunks.append(chunk)
    return all_chunks


def _step_evaluate(question: str, chunks: list) -> bool:
    if not chunks:
        return False
    context_summary = "\n".join(
        f"[{c['filename']} p.{c['page']}]: {c['text'][:200]}" for c in chunks
    )
    system = (
        "You are evaluating whether retrieved document context is sufficient "
        "to answer a financial question. Reply with exactly one word: YES or NO."
    )
    answer = _ask(system, f"Question: {question}\n\nContext:\n{context_summary}")
    return answer.strip().upper().startswith("YES")


def _step_search(sub_questions: list) -> list:
    return web_search(sub_questions[0]) if sub_questions else []


def _step_calculate(question: str, context_text: str) -> Optional[str]:
    # Do this locally without an API call: look for numbers in context
    # Only call Gemini if context has numeric data that might need calculation
    system = (
        "You are a financial analyst. If the question requires a numeric calculation "
        "(growth rate, ratio, margin, YoY change), extract the math expression and "
        'return ONLY a JSON object: {"expression": "<math expr>"}. '
        'If no calculation is needed, return: {"expression": null}.'
    )
    raw = _ask(system, f"Question: {question}\n\nContext:\n{context_text[:1000]}")
    try:
        clean = raw.strip().strip("```json").strip("```").strip()
        data = json.loads(clean)
        expr = data.get("expression")
        if expr:
            return calculator(expr)
    except (json.JSONDecodeError, AttributeError):
        pass
    return None


def _format_context(chunks: list, web_results: list) -> str:
    parts = []
    for c in chunks:
        parts.append(f"[Source: {c['filename']}, p.{c['page']}]\n{c['text']}")
    for r in web_results:
        parts.append(f"[Web: {r['url']}]\n{r['title']}\n{r['content']}")
    return "\n\n---\n\n".join(parts)


def _confidence_level(chunks: list, web_results: list) -> str:
    high_score_chunks = [c for c in chunks if c.get("score", 0) >= 0.75]
    if len(high_score_chunks) >= 3:
        return "High"
    if chunks or web_results:
        return "Medium"
    return "Low"


def _step_synthesize(
    question: str,
    context: str,
    calc_result: Optional[str],
    history: list,
    confidence: str,
) -> str:
    history_text = ""
    if history:
        history_text = "Conversation history:\n" + "\n".join(
            f"{m['role'].capitalize()}: {m['content']}" for m in history
        ) + "\n\n"

    calc_note = f"\nCalculation result: {calc_result}" if calc_result else ""

    system = (
        "You are a senior financial research analyst. "
        "Answer the user's question using ONLY the provided context. "
        "Cite every factual claim with [Source: filename, p.X] or [Web: url]. "
        f"End your answer with: [Confidence: {confidence}]. "
        "Reply in the same language the user used. "
        "Be concise and precise."
    )
    prompt = (
        f"{history_text}"
        f"Question: {question}\n\n"
        f"Context:\n{context}{calc_note}"
    )
    return _ask(system, prompt)


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def answer(question: str, user_id: str) -> str:
    """Run the full agent loop. Returns the final answer string."""
    history = mem.get_history(user_id)
    mem.save_message(user_id, "user", question)

    # API call 1: translate + plan (combined)
    question_en, sub_questions = _step_plan_and_translate(question)

    # Step 2: RETRIEVE (no API call — local ChromaDB)
    chunks = _step_retrieve(sub_questions)

    # API call 2: EVALUATE
    sufficient = _step_evaluate(question_en, chunks)

    # Step 4: SEARCH if needed (Tavily, no Gemini call)
    web_results = []
    if not sufficient:
        web_results = _step_search(sub_questions)

    context_text = _format_context(chunks, web_results)

    # API call 3: SYNTHESIZE + CITE
    confidence = _confidence_level(chunks, web_results)
    answer_text = _step_synthesize(question, context_text, None, history, confidence)

    mem.save_message(user_id, "assistant", answer_text)
    return answer_text
