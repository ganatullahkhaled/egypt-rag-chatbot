"""Optional hallucination check of generated answers via the Groq API.

The generated answer and the retrieved context are sent to Groq, which
is asked to correct anything not supported by the context. Any failure
(no API key, network error, empty reply) falls back silently to the
original answer, exactly as in the original notebook.

The API key is read from the environment only (``GROQ_API_KEY``) and
must never be hard-coded or committed.
"""

from __future__ import annotations

import logging

from .config import Settings

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "أنت مدقق حقائق متخصص في الحضارة المصرية القديمة. "
    "مهمتك إنك تقارن الإجابة المقدمة بالمعلومات (المصادر) المتاحة فقط، "
    "وتتأكد إن كل معلومة في الإجابة موجودة فعلاً في المصادر. "
    "لو لقيت أي معلومة متلخبطة أو مش موجودة في المصادر (هلوسة)، صححها بناءً على المصادر فقط. "
    "لو الإجابة كلها صحيحة ومتوافقة مع المصادر، رجّعها زي ما هي من غير أي تغيير. "
    "رجّع الإجابة النهائية فقط بالعربية الفصحى، من غير أي شرح أو مقدمات أو تعليقات إضافية."
)


def verify_and_fix_answer(
    question: str,
    context: str,
    answer: str,
    settings: Settings | None = None,
    timeout: int = 30,
) -> str:
    """Return a context-checked version of ``answer`` (or the original)."""
    s = settings or Settings.from_env()
    if not s.groq_api_key:
        logger.warning("GROQ_API_KEY is not set; skipping verification")
        return answer

    import requests  # lazy: keeps module import light

    user_prompt = (
        f"المصادر المتاحة:\n{context}\n\n"
        f"السؤال: {question}\n\n"
        f"الإجابة المطلوب التحقق منها:\n{answer}"
    )
    try:
        response = requests.post(
            s.groq_api_url,
            headers={
                "Authorization": f"Bearer {s.groq_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": s.groq_model,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        fixed = response.json()["choices"][0]["message"]["content"].strip()
        return fixed or answer
    except Exception as exc:  # fall back to the original answer
        logger.warning("Groq verification failed (%s); using original answer", exc)
        return answer
