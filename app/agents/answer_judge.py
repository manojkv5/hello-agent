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
        "Score three dimensions separately:\n"
        "A. factual_correctness: claims in the answer are explicitly supported; numbers "
        "and coverage limits appear as the same values in a cited passage; nothing is invented. "
        "A coverage name without a dollar figure does not support a dollar claim. "
        "A cautious 'not in the retrieved evidence' answer can still be factually correct.\n"
        "B. required_information_complete: the answer supplies the specific information "
        "the user asked for (for example a liability dollar amount, or which company "
        "issued a quote). A factually safe fallback is NOT complete if the user asked "
        "for a value or identity that is absent from these passages. Do not guess.\n"
        "C. answers_the_question: the answer is directed at the user's question. "
        "A supported summary of other quote details (coverages, assumptions, PIP, "
        "liability, discounts) is NOT a complete or on-target answer if the asked "
        "fact is missing or only buried in unrelated detail. Extra supported detail "
        "is allowed only when the asked fact is also stated clearly.\n"
        "Decide:\n"
        "- PASS: factually correct AND complete AND answers the question.\n"
        "- RETRY: the requested information is missing from these passages, and unused "
        "retrieval candidates exist (you will be told only yes/no, not their text).\n"
        "- FAIL: unsupported/invented claims, or the requested information is unavailable "
        "and no unused candidates remain, or the answer does not address the question "
        "and no unused candidates remain.\n"
        "Return JSON only with keys decision, reason, missing_information, "
        "factual_correctness, required_information_complete, answers_the_question, "
        "claim_support. "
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
_IDENTITY_QUESTION_TERMS = (
    "quote i have from",
    "insurance quote i have from",
    "what insurance quote",
    "which insurer",
    "which insurance company",
    "who is my insurer",
    "who issued",
    "quote from",
)
_INSURER_CANDIDATE = re.compile(
    r"(?:from|by|insurer|carrier|company)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9&]+)",
    re.IGNORECASE,
)
_INSURER_SKIP = frozenset({"the", "a", "an", "this", "your", "our", "for", "and"})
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

# Money: optional cents as ". 52" or OCR space-cents " 52" (no decimal point).
# Cap money fractional digits at 2 so "1984.5212-month" does not become 1984.5212.
_MONEY_CENTS = r"(?:\s*\.\s*\d{1,2}|\s+\d{2}\b)"
_NUMERIC_TOKEN = re.compile(
    rf"\$\s*\d{{1,3}}(?:[,\s]+\d{{3}})+(?:{_MONEY_CENTS})?|"
    rf"\$\s*\d+(?:{_MONEY_CENTS})?|"
    rf"\d{{1,3}}(?:[,\s]+\d{{3}})+(?:{_MONEY_CENTS})?|"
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
    answers_the_question: bool | None = None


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
    answers = _as_bool(payload.get("answers_the_question"))
    complete = _as_bool(payload.get("required_information_complete"))
    if answers is False:
        complete = False
    return JudgeVerdict(
        decision=decision,
        reason=str(payload.get("reason") or "").strip(),
        missing_information=str(payload.get("missing_information") or "").strip(),
        factual_correctness=_as_bool(payload.get("factual_correctness")),
        required_information_complete=complete,
        answers_the_question=answers,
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


def _normalized_question(question: str) -> str:
    text = re.sub(r"[^a-z0-9\s]", " ", (question or "").casefold())
    return " ".join(text.split())


def requests_insurer_identity(question: str) -> bool:
    text = _normalized_question(question)
    return any(term in text for term in _IDENTITY_QUESTION_TERMS)


def insurer_candidates_from_evidence(chunks: list) -> list[str]:
    evidence = " ".join(
        str(item.get("content") or "")
        for item in chunks or []
        if isinstance(item, dict)
    )
    found = []
    seen = set()
    for match in _INSURER_CANDIDATE.finditer(evidence):
        name = (match.group(1) or "").strip()
        key = name.casefold()
        if len(key) < 3 or key in seen or key in _INSURER_SKIP:
            continue
        seen.add(key)
        found.append(name)
    return found


def answer_names_insurer(answer: str, chunks: list) -> bool:
    names = insurer_candidates_from_evidence(chunks)
    if not names:
        return True
    text = " ".join((answer or "").casefold().split())
    return any(name.casefold() in text for name in names)


def insurer_identity_diagnostic(
    question: str,
    answer: str,
    chunks: list,
    retry_count: int,
    unused_count: int,
) -> dict | None:
    """Public diagnostic for the insurer-identity completeness check. None if unused."""
    if not requests_insurer_identity(question):
        return None
    expected = insurer_candidates_from_evidence(chunks)
    found = answer_names_insurer(answer, chunks)
    can_retry = int(retry_count or 0) < MAX_RETRIES and int(unused_count or 0) > 0
    if found:
        result = "PASS"
    elif can_retry:
        result = "RETRY"
    else:
        result = "FAIL"
    return {
        "identity_check_type": "insurer",
        "expected_identity": ", ".join(expected),
        "identity_found_in_answer": found,
        "identity_check_result": result,
    }


def _log_insurer_identity_diagnostic(fields: dict) -> None:
    logger.info(
        "identity_check_type=%s expected_identity=%s "
        "identity_found_in_answer=%s identity_check_result=%s",
        fields["identity_check_type"],
        fields["expected_identity"],
        fields["identity_found_in_answer"],
        fields["identity_check_result"],
    )
    print(
        f"identity_check_type={fields['identity_check_type']} "
        f"expected_identity={fields['expected_identity']} "
        f"identity_found_in_answer={fields['identity_found_in_answer']} "
        f"identity_check_result={fields['identity_check_result']}",
        flush=True,
    )


def answer_reports_missing(answer: str) -> bool:
    text = " ".join((answer or "").casefold().split())
    return any(term in text for term in _UNAVAILABLE_TERMS)


def _money_decimal(token: str) -> Decimal | None:
    """Parse a currency token. OCR often stores $219.78 as '$ 219 78' or '$ 1, 984. 5212'."""
    raw = (token or "").strip()
    if not raw:
        return None
    if re.search(r"\.", raw):
        collapsed = re.sub(r"[^\d.]", "", re.sub(r"\s+", "", raw))
        if collapsed.count(".") != 1:
            return None
        whole, frac = collapsed.split(".", 1)
        frac = re.sub(r"\D", "", frac)[:2]
        if not whole or whole == "":
            return None
        try:
            return Decimal(f"{whole}.{frac or '0'}")
        except InvalidOperation:
            return None
    if re.search(r"\d\s+\d{2}\b", raw):
        digits = re.sub(r"[^\d]", "", raw)
        if len(digits) < 3:
            return None
        try:
            return Decimal(f"{digits[:-2]}.{digits[-2:]}")
        except InvalidOperation:
            return None
    digits = re.sub(r"[^\d]", "", raw)
    if not digits:
        return None
    try:
        return Decimal(digits)
    except InvalidOperation:
        return None


def _numeric_match_key(token: str) -> tuple | None:
    """Comparable key for a numeric token. Money uses Decimal so 79.6 == 79.60 != 7960."""
    raw = (token or "").strip().lower()
    if not raw:
        return None
    if "%" in raw:
        return ("pct", re.sub(r"\s+", "", raw))
    if raw.count("/") >= 2:
        return ("date", re.sub(r"\s+", "", raw))
    if "$" in raw or re.search(r"\d[,\s]+\d{3}", raw):
        value = _money_decimal(raw)
        return ("dec", value) if value is not None else None
    digits = re.sub(r"[^\d.]", "", raw)
    if not digits or digits.count(".") > 1 or digits in {".", ""}:
        return None
    try:
        return ("dec", Decimal(digits))
    except InvalidOperation:
        return None


def evidence_chunk_indices(chunks: list) -> list:
    """chunk_index values in the evidence list used by the judge and numeric gate."""
    indexes = []
    for item in chunks or []:
        if isinstance(item, dict):
            indexes.append(item.get("chunk_index"))
    return indexes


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
    identity = insurer_identity_diagnostic(
        question, answer, chunks, retry_count, unused_count
    )
    if identity is not None:
        _log_insurer_identity_diagnostic(identity)
        if complete is not False and not identity["identity_found_in_answer"]:
            complete = False
            missing = missing or (
                "The answer does not identify the insurer asked about, even if "
                "other supported quote details are present."
            )
    answers = verdict.answers_the_question
    if answers is False:
        complete = False
        missing = missing or "The answer does not address the user's question."
    can_retry = int(retry_count or 0) < MAX_RETRIES and int(unused_count or 0) > 0
    dimensions_ok = factual is True and complete is True and answers is True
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
    if not dimensions_ok:
        reason = (
            missing
            or verdict.reason
            or "Judge did not explicitly confirm factual correctness, "
            "completeness, and that the answer addresses the question."
        )
        if can_retry:
            return JudgeVerdict(
                decision="RETRY",
                reason=reason,
                missing_information=missing or reason,
                factual_correctness=factual,
                required_information_complete=complete,
                answers_the_question=answers,
            )
        return JudgeVerdict(
            decision="FAIL",
            reason=reason,
            missing_information=missing or reason,
            factual_correctness=factual,
            required_information_complete=complete,
            answers_the_question=answers,
        )
    return JudgeVerdict(
        decision="PASS",
        reason=verdict.reason,
        missing_information=missing,
        factual_correctness=True,
        required_information_complete=True,
        answers_the_question=True,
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
        f"answer judge llm_decision={verdict.decision} reason={verdict.reason} "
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
    evidence_indexes = evidence_chunk_indices(chunks)
    # Retry LLM judge and the deterministic numeric gate share this same list.
    verdict = await judge_answer(
        question,
        answer,
        chunks,
        unused_candidates_available=unused_count > 0 and retry_count < MAX_RETRIES,
    )
    llm_decision = verdict.decision
    missing_numeric = unsupported_numeric_claims(answer, chunks)
    verdict = apply_completeness_gate(
        verdict,
        question=question,
        answer=answer,
        chunks=chunks,
        retry_count=retry_count,
        unused_count=unused_count,
    )
    decision = apply_retry_limit(verdict.decision, retry_count)
    print(
        f"answer judge llm_decision={llm_decision} "
        f"numeric_unsupported={missing_numeric or []} "
        f"evidence_chunk_indices={evidence_indexes} "
        f"decision={decision}",
        flush=True,
    )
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
        llm_judge_decision=llm_decision,
        numeric_unsupported=missing_numeric or [],
        evidence_chunk_indices=evidence_indexes,
        evidence_count=len(evidence_indexes),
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
