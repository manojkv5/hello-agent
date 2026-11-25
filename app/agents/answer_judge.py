"""LLM-as-a-judge for mandatory document answers."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END

from app.agents.document_question import last_user_question
from app.observability.chat_metrics import elapsed_ms, log_metric, record_llm_call

logger = logging.getLogger(__name__)

DECISIONS = {"PASS", "RETRY", "FAIL"}
MAX_RETRIES = 1
SAFE_FALLBACK = (
    "The available document evidence is insufficient to establish a reliable answer. "
    "I cannot confirm coverage amounts or other policy details from the retrieved passages."
)

JUDGE_SYSTEM = SystemMessage(
    content=(
        "You are a strict RAG answer judge. Compare the assistant answer only to the "
        "supplied evidence passages. Ignore prior conversation, general knowledge, and "
        "any mention of unused retrieval candidates; those candidates are not evidence.\n"
        "Score two dimensions separately:\n"
        "A. factual_correctness: claims in the answer are explicitly supported; numbers "
        "and coverage limits appear as the same values in a cited passage; nothing is invented. "
        "A coverage name without a dollar figure does not support a dollar claim. "
        "A cautious 'not in the retrieved evidence' answer can still be factually correct.\n"
        "B. required_information_complete: the answer supplies the specific information "
        "the user asked for (for example a liability dollar amount). A factually safe "
        "fallback is NOT complete if the user asked for a value that is absent from these "
        "passages. Do not guess the missing value.\n"
        "Decide:\n"
        "- PASS: factually correct AND complete.\n"
        "- RETRY: the requested information is missing from these passages, and unused "
        "retrieval candidates exist (you will be told only yes/no, not their text).\n"
        "- FAIL: unsupported/invented claims, or the requested information is unavailable "
        "and no unused candidates remain.\n"
        "Return JSON only with keys decision, reason, missing_information, "
        "factual_correctness, required_information_complete, claim_support. "
        "claim_support is a list of {claim, passage, supported} objects."
    )
)

_VALUE_QUESTION_TERMS = (
    "how much",
    "amount",
    "limit",
    "limits",
    "premium",
    "deductible",
    "dollar",
    "coverage for",
)
_UNAVAILABLE_TERMS = (
    "not enough",
    "do not provide",
    "does not provide",
    "do not contain",
    "does not contain",
    "insufficient",
    "cannot confirm",
    "not available",
    "not in the retrieved",
    "not in the available",
    "do not state",
    "does not state",
    "no dollar",
    "no amount",
)

_NUMERIC_TOKEN = re.compile(
    r"\$\s*\d{1,3}(?:[,\s]+\d{3})+(?:\s*\.\s*\d+)?|"
    r"\$\s*\d+(?:\s*\.\s*\d+)?|"
    r"\d{1,3}(?:[,\s]+\d{3})+(?:\s*\.\s*\d+)?|"
    r"\d+(?:\.\d+)?\s*%|"
    r"\d{1,2}\s*/\s*\d{1,2}\s*/\s*\d{2,4}|"
    r"\d+\s*\.\s*\d+"
)

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)

_judge_llm = None


@dataclass
class JudgeVerdict:
    decision: str
    reason: str
    missing_information: str = ""
    factual_correctness: bool | None = None
    required_information_complete: bool | None = None


def _llm():
    global _judge_llm
    if _judge_llm is None:
        _judge_llm = ChatOpenAI(model="gpt-4.1-mini")
    return _judge_llm


def last_generated_answer(messages) -> str:
    for message in reversed(messages or []):
        if getattr(message, "type", "") != "ai":
            continue
        if getattr(message, "tool_calls", None):
            continue
        content = getattr(message, "content", "")
        if isinstance(content, list):
            text = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        else:
            text = str(content or "")
        return text.strip()
    return ""


def _evidence_block(chunks: list) -> str:
    if not chunks:
        return "(no evidence)"
    parts = []
    for index, item in enumerate(chunks, start=1):
        if not isinstance(item, dict):
            continue
        parts.append(
            f"[{index}] source={item.get('source')} chunk_index={item.get('chunk_index')}\n"
            f"{item.get('content') or ''}"
        )
    return "\n\n".join(parts) or "(no evidence)"


def parse_verdict(raw) -> JudgeVerdict:
    text = raw if isinstance(raw, str) else str(raw or "")
    match = _JSON_BLOCK.search(text)
    if not match:
        return JudgeVerdict(
            decision="FAIL",
            reason="Judge returned unparseable output.",
        )
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return JudgeVerdict(
            decision="FAIL",
            reason="Judge returned invalid JSON.",
        )
    if not isinstance(payload, dict):
        return JudgeVerdict(decision="FAIL", reason="Judge JSON was not an object.")
    decision = str(payload.get("decision") or "").strip().upper()
    if decision not in DECISIONS:
        return JudgeVerdict(
            decision="FAIL",
            reason="Judge decision was missing or invalid.",
        )
    return JudgeVerdict(
        decision=decision,
        reason=str(payload.get("reason") or "").strip(),
        missing_information=str(payload.get("missing_information") or "").strip(),
        factual_correctness=_as_bool(payload.get("factual_correctness")),
        required_information_complete=_as_bool(
            payload.get("required_information_complete")
        ),
    )


def _as_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        raw = value.strip().lower()
        if raw in {"true", "yes", "1"}:
            return True
        if raw in {"false", "no", "0"}:
            return False
    return None


def requests_specific_value(question: str) -> bool:
    text = " ".join((question or "").casefold().split())
    return any(term in text for term in _VALUE_QUESTION_TERMS)


def answer_reports_missing(answer: str) -> bool:
    text = " ".join((answer or "").casefold().split())
    return any(term in text for term in _UNAVAILABLE_TERMS)


def _numeric_match_key(token: str) -> tuple | None:
    """Comparable key for a numeric token. Money uses Decimal so 79.6 == 79.60 != 7960."""
    raw = (token or "").strip().lower()
    if not raw:
        return None
    if "%" in raw:
        return ("pct", re.sub(r"\s+", "", raw))
    if raw.count("/") >= 2:
        return ("date", re.sub(r"\s+", "", raw))
    digits = re.sub(r"[^\d.]", "", raw)
    if not digits or digits.count(".") > 1 or digits in {".", ""}:
        return None
    try:
        return ("dec", Decimal(digits))
    except InvalidOperation:
        return None


def numeric_tokens(text: str) -> list[str]:
    return [match.group(0) for match in _NUMERIC_TOKEN.finditer(text or "")]


def unsupported_numeric_claims(answer: str, chunks: list) -> list[str]:
    """Amounts in the answer that do not appear in the supplied evidence text."""
    evidence = " ".join(
        str(item.get("content") or "")
        for item in chunks or []
        if isinstance(item, dict)
    )
    allowed = set()
    for token in numeric_tokens(evidence):
        key = _numeric_match_key(token)
        if key is not None:
            allowed.add(key)
    missing = []
    seen = set()
    for token in numeric_tokens(answer):
        key = _numeric_match_key(token)
        stripped = token.strip()
        if not key or key in allowed or stripped in seen:
            continue
        seen.add(stripped)
        missing.append(stripped)
    return missing


def apply_evidence_gate(
    verdict: JudgeVerdict,
    answer: str,
    chunks: list,
    retry_count: int,
) -> JudgeVerdict:
    """Override PASS when numeric claims are not explicitly in the evidence."""
    missing = unsupported_numeric_claims(answer, chunks)
    if not missing:
        return verdict
    detail = (
        "Unsupported numeric claim(s) not present in the supplied evidence: "
        + ", ".join(missing)
        + ". Naming a coverage is not enough to support a dollar limit."
    )
    decision = "RETRY" if int(retry_count or 0) < MAX_RETRIES else "FAIL"
    return JudgeVerdict(
        decision=decision,
        reason=detail,
        missing_information=detail,
        factual_correctness=False,
        required_information_complete=False,
    )


def apply_completeness_gate(
    verdict: JudgeVerdict,
    *,
    question: str,
    answer: str,
    chunks: list,
    retry_count: int,
    unused_count: int,
) -> JudgeVerdict:
    """PASS only if factually supported and the requested information is complete."""
    verdict = apply_evidence_gate(verdict, answer, chunks, retry_count)
    factual = verdict.factual_correctness
    complete = verdict.required_information_complete
    missing = verdict.missing_information
    unsupported = unsupported_numeric_claims(answer, chunks)
    if unsupported:
        factual = False
        missing = missing or (
            "Unsupported numeric claim(s) not present in the supplied evidence: "
            + ", ".join(unsupported)
        )
    supported_amount = bool(numeric_tokens(answer)) and not unsupported
    if (
        not supported_amount
        and complete is not False
        and requests_specific_value(question)
        and answer_reports_missing(answer)
    ):
        complete = False
        missing = missing or (
            "Requested value is not present in the supplied evidence. "
            "A safe fallback is not complete."
        )
    can_retry = int(retry_count or 0) < MAX_RETRIES and int(unused_count or 0) > 0
    if factual is False:
        decision = "RETRY" if can_retry else "FAIL"
        reason = missing or verdict.reason or "Answer contains unsupported claims."
        return JudgeVerdict(
            decision=decision,
            reason=reason,
            missing_information=missing,
            factual_correctness=False,
            required_information_complete=complete,
        )
    if complete is False:
        if can_retry:
            reason = (
                "RETRY because required information is incomplete and unused "
                "retrieval candidates remain. "
                + (missing or verdict.reason or "")
            )
            return JudgeVerdict(
                decision="RETRY",
                reason=reason.strip(),
                missing_information=missing,
                factual_correctness=True if factual is not False else factual,
                required_information_complete=False,
            )
        return JudgeVerdict(
            decision="FAIL",
            reason=missing or verdict.reason or "Required information is unavailable.",
            missing_information=missing,
            factual_correctness=True if factual is not False else factual,
            required_information_complete=False,
        )
    if verdict.decision == "RETRY":
        if can_retry:
            return JudgeVerdict(
                decision="RETRY",
                reason=verdict.reason,
                missing_information=missing,
                factual_correctness=factual,
                required_information_complete=complete,
            )
        return JudgeVerdict(
            decision="FAIL",
            reason="No unused retrieval candidates remain. " + (verdict.reason or ""),
            missing_information=missing,
            factual_correctness=factual,
            required_information_complete=complete,
        )
    if verdict.decision == "FAIL":
        return verdict
    return JudgeVerdict(
        decision="PASS",
        reason=verdict.reason,
        missing_information=missing,
        factual_correctness=True if factual is not False else factual,
        required_information_complete=True if complete is not False else complete,
    )


def apply_retry_limit(decision: str, retry_count: int) -> str:
    if decision == "RETRY" and int(retry_count or 0) >= MAX_RETRIES:
        return "FAIL"
    return decision if decision in DECISIONS else "FAIL"


def route_after_judge(state: dict) -> str:
    decision = str(state.get("judge_decision") or "").upper()
    retry_count = int(state.get("judge_retry_count") or 0)
    if decision == "RETRY" and retry_count < MAX_RETRIES:
        return "recover_evidence"
    return END


async def judge_answer(
    question: str,
    answer: str,
    chunks: list,
    llm=None,
    unused_candidates_available: bool = False,
) -> JudgeVerdict:
    started = time.perf_counter()
    human = HumanMessage(
        content=(
            f"Question:\n{question or ''}\n\n"
            f"Answer:\n{answer or ''}\n\n"
            f"Evidence passages:\n{_evidence_block(chunks)}\n\n"
            "Unused retrieval candidates exist (not shown; not evidence): "
            f"{'yes' if unused_candidates_available else 'no'}."
        )
    )
    try:
        response = await (llm or _llm()).ainvoke([JUDGE_SYSTEM, human])
        record_llm_call(response, elapsed_ms(started), role="judge")
        content = getattr(response, "content", "")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        verdict = parse_verdict(content)
    except Exception as exc:
        logger.exception("answer judge failed")
        record_llm_call(None, elapsed_ms(started), role="judge")
        verdict = JudgeVerdict(
            decision="FAIL",
            reason=f"Judge error: {exc.__class__.__name__}",
        )
    verdict.reason = verdict.reason or ""
    print(
        f"answer judge decision={verdict.decision} reason={verdict.reason} "
        f"latency_ms={elapsed_ms(started):.1f}",
        flush=True,
    )
    return verdict


async def run_answer_judge(state: dict) -> dict:
    started = time.perf_counter()
    messages = state.get("messages") or []
    question = last_user_question(messages)
    answer = last_generated_answer(messages)
    chunks = state.get("evidence_chunks") or []
    retry_count = int(state.get("judge_retry_count") or 0)
    from app.agents.evidence_recovery import count_unused_candidates

    unused_count = count_unused_candidates(
        state.get("cross_encoder_ranked") or state.get("rrf_candidates") or [],
        chunks,
    )
    verdict = await judge_answer(
        question,
        answer,
        chunks,
        unused_candidates_available=unused_count > 0 and retry_count < MAX_RETRIES,
    )
    verdict = apply_completeness_gate(
        verdict,
        question=question,
        answer=answer,
        chunks=chunks,
        retry_count=retry_count,
        unused_count=unused_count,
    )
    decision = apply_retry_limit(verdict.decision, retry_count)
    if decision != verdict.decision:
        logger.info(
            "answer judge retry denied retry_count=%s original=%s",
            retry_count,
            verdict.decision,
        )
        print(
            f"answer judge retry denied retry_count={retry_count} -> FAIL",
            flush=True,
        )
        verdict = JudgeVerdict(
            decision="FAIL",
            reason="Maximum one evidence recovery already used. " + (verdict.reason or ""),
            missing_information=verdict.missing_information,
        )
        decision = "FAIL"
    log_metric(
        "judge",
        log=logger,
        factual_correctness=verdict.factual_correctness,
        required_information_complete=verdict.required_information_complete,
        missing_information=verdict.missing_information or None,
        recovery_requested=decision == "RETRY",
        unused_candidates=unused_count,
        retry_count=retry_count,
        final_judge_decision=decision,
        reason=verdict.reason,
        latency_ms=elapsed_ms(started),
        role="judge",
    )
    if decision == "FAIL":
        return {
            "messages": [AIMessage(content=SAFE_FALLBACK)],
            "judge_decision": "FAIL",
            "judge_validated": False,
        }
    return {
        "judge_decision": decision,
        "judge_validated": decision == "PASS",
    }
