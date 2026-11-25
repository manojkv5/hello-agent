"""Focused tests for explicit remember/forget detection (no LLM, no DynamoDB)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.memory.memory_detector import detect_memory_intent


@pytest.mark.parametrize(
    "message",
    [
        "Remember that I prefer concise answers.",
        "Please remember that I prefer concise answers.",
        "I want you to remember that I prefer short explanations.",
        "I want you to remember my PO approval preference.",
        "Going forward, always require HITL approval for PO submissions.",
        "Going forward, require HITL approval for PO submissions.",
        "From now on, use AWS Bedrock for this project.",
        "From now on always prefer brief answers.",
        "Don't forget that I prefer concise answers.",
        "Don't forget my preference for short explanations.",
        "Do not forget that I work in us-east-1.",
        "My preference is to receive short explanations.",
    ],
)
def test_positive_remember(message):
    assert detect_memory_intent(message) == "remember"


@pytest.mark.parametrize(
    "message",
    [
        "Forget my previous preference.",
        "Forget that I prefer concise answers.",
        "Forget about the Bedrock preference.",
        "Please forget my previous preference.",
        "Stop remembering.",
        "Stop remembering my concise preference.",
        "Stop remembering that I prefer short answers.",
        "Don't remember my previous preference.",
        "Do not remember the HITL PO rule.",
        "Delete my preference",
        "Delete my memories",
    ],
)
def test_positive_forget(message):
    assert detect_memory_intent(message) == "forget"


@pytest.mark.parametrize(
    "message",
    [
        "What is 12 multiplied by 8?",
        "What is my Family Liability Protection limit?",
        "Create a purchase order for 10 printers.",
        "I remember that 2 plus 2 is 4.",
        "Please look up PO-1001.",
        "Always be kind when answering math questions.",
        "Going forward, what is the status of PO-1001?",
        "From now on, how should I submit a purchase order?",
    ],
)
def test_negative_ordinary_messages(message):
    assert detect_memory_intent(message) is None


@pytest.mark.parametrize(
    "message",
    [
        "Do you remember what we discussed?",
        "Do you remember what we discussed earlier?",
        "Do you remember when we created PO-1001?",
        "Remember when we created PO-1001?",
        "Remember what we discussed about coverage?",
        "Can you remember what we discussed?",
        "Did you remember the number from earlier?",
        "Do you remember?",
    ],
)
def test_recall_questions_are_not_instructions(message):
    assert detect_memory_intent(message) is None


@pytest.mark.parametrize(
    "message",
    [
        "",
        "   ",
        None,
        "remember",
        "forget",
        "please remember",
        "going forward",
        "from now on",
        "don't forget",
    ],
)
def test_empty_and_incomplete_phrases(message):
    assert detect_memory_intent(message) is None


@pytest.mark.parametrize(
    "message, expected",
    [
        ("Remember that I prefer concise answers?", "remember"),
        ("Forget my previous preference?", "forget"),
        ("Please remember I like brief replies", "remember"),
        ("PLEASE REMEMBER THAT I PREFER CONCISE ANSWERS.", "remember"),
        ("forget MY previous preference.", "forget"),
    ],
)
def test_punctuation_and_case_variants(message, expected):
    assert detect_memory_intent(message) == expected
