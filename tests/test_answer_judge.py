import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END

from app.agents import rag_agent
from app.agents.answer_judge import (
    SAFE_FALLBACK,
    apply_evidence_gate,
    apply_retry_limit,
    judge_answer,
    last_generated_answer,
    numeric_tokens,
    parse_verdict,
    route_after_judge,
    run_answer_judge,
    unsupported_numeric_claims,
)
from app.agents.document_retrieval import build_document_answer_messages
from app.agents.evidence_recovery import recover_evidence, select_additional_chunks


def _chunk(index, content=None):
    return {
        "source": "quote.pdf",
        "chunk_index": index,
        "content": content or f"passage {index}",
        "metadata": {},
        "reranker_score": 1.0 - (index * 0.05),
    }


def _llm(content: str, error=None):
    llm = MagicMock()
    if error is not None:
        llm.ainvoke = AsyncMock(side_effect=error)
    else:
        llm.ainvoke = AsyncMock(return_value=SimpleNamespace(content=content))
    return llm


class JudgeParsingTests(unittest.TestCase):
    def test_parse_valid_json(self):
        verdict = parse_verdict(
            '```json\n{"decision":"PASS","reason":"supported","missing_information":""}\n```'
        )
        self.assertEqual(verdict.decision, "PASS")
        self.assertEqual(verdict.reason, "supported")

    def test_invalid_json_fails_safe(self):
        verdict = parse_verdict("not json")
        self.assertEqual(verdict.decision, "FAIL")

    def test_second_retry_is_denied(self):
        self.assertEqual(apply_retry_limit("RETRY", 0), "RETRY")
        self.assertEqual(apply_retry_limit("RETRY", 1), "FAIL")
        self.assertEqual(apply_retry_limit("PASS", 1), "PASS")

    def test_route_pass_ends_without_recovery(self):
        self.assertEqual(route_after_judge({"judge_decision": "PASS"}), END)

    def test_route_retry_recovers_once(self):
        self.assertEqual(
            route_after_judge({"judge_decision": "RETRY", "judge_retry_count": 0}),
            "recover_evidence",
        )
        self.assertEqual(
            route_after_judge({"judge_decision": "RETRY", "judge_retry_count": 1}),
            END,
        )


class JudgeNodeTests(unittest.IsolatedAsyncioTestCase):
    async def test_pass_does_not_replace_answer(self):
        state = {
            "messages": [
                HumanMessage(content="What is my coverage?"),
                AIMessage(content="Family liability is $500,000."),
            ],
            "evidence_chunks": [_chunk(7, "Family Liability Protection $500,000")],
            "judge_retry_count": 0,
        }
        with patch(
            "app.agents.answer_judge.judge_answer",
            new=AsyncMock(
                return_value=parse_verdict(
                    '{"decision":"PASS","reason":"supported","missing_information":""}'
                )
            ),
        ):
            result = await run_answer_judge(state)
        self.assertEqual(result["judge_decision"], "PASS")
        self.assertTrue(result["judge_validated"])
        self.assertNotIn("messages", result)

    async def test_retry_requests_recovery(self):
        with patch(
            "app.agents.answer_judge.judge_answer",
            new=AsyncMock(
                return_value=parse_verdict(
                    '{"decision":"RETRY","reason":"limit missing","missing_information":"family liability"}'
                )
            ),
        ):
            result = await run_answer_judge(
                {
                    "messages": [
                        HumanMessage(content="What is my coverage?"),
                        AIMessage(content="Not enough information."),
                    ],
                    "evidence_chunks": [_chunk(1)],
                    "cross_encoder_ranked": [_chunk(index) for index in range(1, 12)],
                    "judge_retry_count": 0,
                }
            )
        self.assertEqual(result["judge_decision"], "RETRY")
        self.assertFalse(result["judge_validated"])
        self.assertEqual(route_after_judge({**result, "judge_retry_count": 0}), "recover_evidence")

    async def test_second_retry_returns_safe_fallback(self):
        with patch(
            "app.agents.answer_judge.judge_answer",
            new=AsyncMock(
                return_value=parse_verdict(
                    '{"decision":"RETRY","reason":"still missing","missing_information":"x"}'
                )
            ),
        ):
            result = await run_answer_judge(
                {
                    "messages": [
                        HumanMessage(content="What is my coverage?"),
                        AIMessage(content="Still unsure."),
                    ],
                    "evidence_chunks": [_chunk(1)],
                    "judge_retry_count": 1,
                }
            )
        self.assertEqual(result["judge_decision"], "FAIL")
        self.assertFalse(result["judge_validated"])
        self.assertEqual(result["messages"][0].content, SAFE_FALLBACK)
        self.assertEqual(route_after_judge(result), END)

    async def test_judge_exception_returns_safe_fallback(self):
        verdict = await judge_answer(
            "What is my coverage?",
            "It is $500,000.",
            [_chunk(1)],
            llm=_llm("", error=RuntimeError("openai down")),
        )
        self.assertEqual(verdict.decision, "FAIL")
        with patch(
            "app.agents.answer_judge.judge_answer",
            new=AsyncMock(
                return_value=parse_verdict(
                    '{"decision":"FAIL","reason":"Judge error: RuntimeError","missing_information":""}'
                )
            ),
        ):
            result = await run_answer_judge(
                {
                    "messages": [
                        HumanMessage(content="What is my coverage?"),
                        AIMessage(content="Guessing $1,000,000."),
                    ],
                    "evidence_chunks": [],
                    "judge_retry_count": 0,
                }
            )
        self.assertEqual(result["messages"][0].content, SAFE_FALLBACK)

    async def test_judge_receives_retrieved_passages(self):
        llm = _llm(
            '{"decision":"PASS","reason":"ok","missing_information":""}'
        )
        await judge_answer(
            "What is my family liability coverage limit?",
            "The documents do not provide enough information.",
            [_chunk(7, "Family Liability Protection $500,000")],
            llm=llm,
        )
        prompt = llm.ainvoke.await_args.args[0]
        human = prompt[-1].content
        self.assertIn("Family Liability Protection $500,000", human)
        self.assertIn("What is my family liability coverage limit?", human)

    def test_last_generated_answer_skips_tool_calls(self):
        text = last_generated_answer(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "search_knowledge_base", "id": "x", "args": {}}],
                ),
                AIMessage(content="Final answer"),
            ]
        )
        self.assertEqual(text, "Final answer")


class RecoveryAndCacheTests(unittest.IsolatedAsyncioTestCase):
    def test_retry_selects_next_unused_ranks_in_order(self):
        ranked = [_chunk(index) for index in range(1, 12)]
        used = ranked[:5]
        extra = select_additional_chunks(ranked, used, limit=5)
        self.assertEqual([item["chunk_index"] for item in extra], [6, 7, 8, 9, 10])

    def test_recovery_expands_evidence_without_new_search(self):
        ranked = [_chunk(index) for index in range(1, 14)]
        used = ranked[:5]
        tool_json = json.dumps({"success": True, "chunks": used, "chunk_count": 5})
        state = {
            "messages": [
                HumanMessage(content="What is my coverage?"),
                ToolMessage(
                    content=tool_json,
                    name="search_knowledge_base",
                    tool_call_id="mandatory-search-knowledge-base",
                ),
                AIMessage(content="Not enough information."),
            ],
            "cross_encoder_ranked": ranked,
            "rrf_candidates": ranked,
            "evidence_chunks": used,
            "judge_retry_count": 0,
        }
        with patch(
            "app.agents.evidence_recovery.search_knowledge_base",
            create=True,
        ) as mock_search:
            result = recover_evidence(state)
        mock_search.invoke = getattr(mock_search, "invoke", MagicMock())
        self.assertEqual(result["judge_retry_count"], 1)
        self.assertEqual(len(result["evidence_chunks"]), 13)
        self.assertEqual(
            [item["chunk_index"] for item in result["evidence_chunks"][5:]],
            [6, 7, 8, 9, 10, 11, 12, 13],
        )
        expanded = json.loads(result["messages"][1].content)
        self.assertEqual(expanded["chunk_count"], 13)
        prompt = build_document_answer_messages(
            [*state["messages"], *result["messages"]]
        )
        joined = " ".join(str(getattr(item, "content", "")) for item in prompt)
        self.assertIn("passage 7", joined)

    def test_no_additional_candidates_safe_fallback(self):
        used = [_chunk(1)]
        result = recover_evidence(
            {
                "messages": [HumanMessage(content="What is my coverage?")],
                "cross_encoder_ranked": used,
                "evidence_chunks": used,
            }
        )
        self.assertEqual(result["judge_decision"], "FAIL")
        self.assertEqual(result["messages"][0].content, SAFE_FALLBACK)

    async def test_cache_hit_skips_judge(self):
        graph = MagicMock()
        with patch.object(rag_agent, "_require_graph", return_value=graph), patch(
            "app.agents.rag_agent.get_cached_response",
            return_value={"answer": "Cached $500,000.", "chunks": [], "chunk_count": 0},
        ), patch(
            "app.agents.answer_judge.judge_answer",
            new=AsyncMock(),
        ) as mock_judge, patch(
            "app.agents.rag_agent.append_turn"
        ):
            result = await rag_agent.ask(
                "What is my family liability coverage limit?",
                "t-cache-judge",
            )
        self.assertTrue(result["cache_hit"])
        graph.ainvoke.assert_not_called()
        mock_judge.assert_not_called()

    async def test_cache_miss_pass_stores_validated_answer(self):
        graph = MagicMock()
        graph.get_state.return_value.values = {"messages": []}
        tool_json = json.dumps(
            {
                "success": True,
                "chunks": [_chunk(7, "limit $500,000")],
                "chunk_count": 1,
            }
        )
        graph.ainvoke = AsyncMock(
            return_value={
                "messages": [
                    HumanMessage(content="What is my coverage?"),
                    ToolMessage(
                        content=tool_json,
                        name="search_knowledge_base",
                        tool_call_id="mandatory-search-knowledge-base",
                    ),
                    AIMessage(content="Your coverage limit is $500,000."),
                ],
                "judge_validated": True,
                "judge_decision": "PASS",
            }
        )
        with patch.object(rag_agent, "_require_graph", return_value=graph), patch(
            "app.agents.rag_agent.get_cached_response",
            return_value=None,
        ), patch(
            "app.agents.rag_agent.store_cached_response"
        ) as mock_store, patch(
            "app.agents.rag_agent.append_turn"
        ):
            result = await rag_agent.ask("What is my coverage?", "t-pass")
        self.assertFalse(result["cache_hit"])
        mock_store.assert_called_once()
        self.assertEqual(mock_store.call_args.args[1]["answer"], "Your coverage limit is $500,000.")

    async def test_failed_validation_is_not_cached(self):
        graph = MagicMock()
        graph.get_state.return_value.values = {"messages": []}
        tool_json = json.dumps(
            {
                "success": True,
                "chunks": [_chunk(1)],
                "chunk_count": 1,
            }
        )
        graph.ainvoke = AsyncMock(
            return_value={
                "messages": [
                    HumanMessage(content="What is my coverage?"),
                    ToolMessage(
                        content=tool_json,
                        name="search_knowledge_base",
                        tool_call_id="mandatory-search-knowledge-base",
                    ),
                    AIMessage(content=SAFE_FALLBACK),
                ],
                "judge_validated": False,
                "judge_decision": "FAIL",
            }
        )
        with patch.object(rag_agent, "_require_graph", return_value=graph), patch(
            "app.agents.rag_agent.get_cached_response",
            return_value=None,
        ), patch(
            "app.agents.rag_agent.store_cached_response"
        ) as mock_store, patch(
            "app.agents.rag_agent.append_turn"
        ):
            result = await rag_agent.ask("What is my coverage?", "t-fail")
        self.assertEqual(result["answer"], SAFE_FALLBACK)
        mock_store.assert_not_called()

    def test_dollar_amount_matches_evidence_with_dollar_sign(self):
        missing = unsupported_numeric_claims(
            "Smoke Free Discount = $79.60.",
            [_chunk(1, "Smoke Free Discount $79.60")],
        )
        self.assertEqual(missing, [])

    def test_dollar_amount_matches_bare_decimal_in_evidence(self):
        missing = unsupported_numeric_claims(
            "Smoke Free Discount = $79.60.",
            [_chunk(1, "Smoke Free Discount 79.60")],
        )
        self.assertEqual(missing, [])

    def test_dollar_amount_matches_decimal_followed_by_dollars(self):
        missing = unsupported_numeric_claims(
            "Smoke Free Discount = $79.60.",
            [_chunk(1, "discount of 79.60 dollars")],
        )
        self.assertEqual(missing, [])

    def test_spaced_cents_in_extracted_evidence_support_79_60(self):
        missing = unsupported_numeric_claims(
            "Smoke Free Discount = $79.60.",
            [_chunk(1, "smoke free discount $ 79. 60")],
        )
        self.assertEqual(missing, [])

    def test_spaced_cents_do_not_support_7960(self):
        missing = unsupported_numeric_claims(
            "Smoke Free Discount = $7960.",
            [_chunk(1, "smoke free discount $ 79. 60")],
        )
        self.assertEqual(missing, ["$7960"])

    def test_spaced_cents_do_not_support_79_61(self):
        missing = unsupported_numeric_claims(
            "Smoke Free Discount = $79.61.",
            [_chunk(1, "smoke free discount $ 79. 60")],
        )
        self.assertEqual(missing, ["$79.61"])

    def test_trailing_zero_cents_are_equivalent(self):
        missing = unsupported_numeric_claims(
            "Smoke Free Discount = $79.60.",
            [_chunk(1, "Smoke Free Discount 79.6")],
        )
        self.assertEqual(missing, [])

    def test_dollar_amount_absent_from_evidence_is_unsupported(self):
        missing = unsupported_numeric_claims(
            "Smoke Free Discount = $79.60.",
            [_chunk(1, "Smoke Free Discount is included on the quote.")],
        )
        self.assertEqual(missing, ["$79.60"])

    def test_integer_7960_does_not_support_79_60(self):
        missing = unsupported_numeric_claims(
            "Smoke Free Discount = $79.60.",
            [_chunk(1, "Reference code 7960 appears on the form.")],
        )
        self.assertEqual(missing, ["$79.60"])

    def test_invented_amount_is_rejected(self):
        missing = unsupported_numeric_claims(
            "Family liability protection is $9,999,999.",
            [_chunk(7, "family liability protection $ 500, 000 included")],
        )
        self.assertTrue(missing)
        gated = apply_evidence_gate(
            parse_verdict(
                '{"decision":"PASS","reason":"supported","missing_information":""}'
            ),
            "Family liability protection is $9,999,999.",
            [_chunk(7, "family liability protection $ 500, 000 included")],
            retry_count=1,
        )
        self.assertEqual(gated.decision, "FAIL")

    def test_percentage_tokens_still_match(self):
        self.assertEqual(numeric_tokens("rate is 12.5%"), ["12.5%"])
        missing = unsupported_numeric_claims(
            "The surcharge is 12.5%.",
            [_chunk(1, "surcharge 12.5% of premium")],
        )
        self.assertEqual(missing, [])

    def test_date_tokens_still_match(self):
        self.assertEqual(numeric_tokens("effective 03/15/2024"), ["03/15/2024"])
        missing = unsupported_numeric_claims(
            "The policy is effective 03/15/2024.",
            [_chunk(1, "effective date 03/15/2024")],
        )
        self.assertEqual(missing, [])

    def test_thousands_grouped_amounts_still_match(self):
        self.assertIn("$500,000", numeric_tokens("limit is $500,000"))
        missing = unsupported_numeric_claims(
            "Family liability protection is $500,000 per occurrence.",
            [_chunk(7, "family liability protection $ 500, 000 included")],
        )
        self.assertEqual(missing, [])

    def test_family_liability_name_does_not_support_dollar_limit(self):
        chunks = [
            _chunk(
                17,
                "family liability protection - can help protect you from financial "
                "loss if you are legally obligated to pay for another person's injuries.",
            )
        ]
        missing = unsupported_numeric_claims(
            "Family liability protection is $500,000 per occurrence.",
            chunks,
        )
        self.assertTrue(missing)
        gated = apply_evidence_gate(
            parse_verdict('{"decision":"PASS","reason":"passage 2 supports it","missing_information":""}'),
            "Family liability protection is $500,000 per occurrence.",
            chunks,
            retry_count=0,
        )
        self.assertEqual(gated.decision, "RETRY")

    async def test_unsupported_amount_requests_retry_when_recovery_available(self):
        with patch(
            "app.agents.answer_judge.judge_answer",
            new=AsyncMock(
                return_value=parse_verdict(
                    '{"decision":"PASS","reason":"passage [2] supports $500,000","missing_information":""}'
                )
            ),
        ):
            result = await run_answer_judge(
                {
                    "messages": [
                        HumanMessage(
                            content="What liability amount does my home insurance cover?"
                        ),
                        AIMessage(
                            content="Your family liability protection is $500,000 per occurrence."
                        ),
                    ],
                    "evidence_chunks": [
                        _chunk(
                            17,
                            "family liability protection - can help protect you from financial loss.",
                        )
                    ],
                    "cross_encoder_ranked": [_chunk(index) for index in range(1, 12)],
                    "judge_retry_count": 0,
                }
            )
        self.assertEqual(result["judge_decision"], "RETRY")
        self.assertFalse(result["judge_validated"])
        self.assertEqual(
            route_after_judge({**result, "judge_retry_count": 0}),
            "recover_evidence",
        )

    async def test_retry_flow_bare_decimal_discount_ends_pass(self):
        ranked = [_chunk(index) for index in range(1, 14)]
        ranked[10]["content"] = "Smoke Free Discount 79.60"
        used = ranked[:5]
        with patch(
            "app.agents.answer_judge.judge_answer",
            new=AsyncMock(
                return_value=parse_verdict(
                    '{"decision":"RETRY","reason":"discount amount missing",'
                    '"factual_correctness":true,"required_information_complete":false,'
                    '"missing_information":"smoke free discount"}'
                )
            ),
        ):
            initial = await run_answer_judge(
                {
                    "messages": [
                        HumanMessage(content="What is the smoke free discount amount?"),
                        AIMessage(
                            content=(
                                "The documents do not state a dollar amount for the discount."
                            )
                        ),
                    ],
                    "evidence_chunks": used,
                    "cross_encoder_ranked": ranked,
                    "judge_retry_count": 0,
                }
            )
        self.assertEqual(initial["judge_decision"], "RETRY")
        recovered = recover_evidence(
            {
                "messages": [
                    HumanMessage(content="What is the smoke free discount amount?"),
                    AIMessage(
                        content="The documents do not state a dollar amount for the discount."
                    ),
                ],
                "cross_encoder_ranked": ranked,
                "evidence_chunks": used,
                "judge_retry_count": 0,
            }
        )
        self.assertEqual(recovered["judge_retry_count"], 1)
        self.assertIn("Smoke Free Discount 79.60", recovered["evidence_chunks"][10]["content"])
        with patch(
            "app.agents.answer_judge.judge_answer",
            new=AsyncMock(
                return_value=parse_verdict(
                    '{"decision":"PASS","reason":"$79.60 is supported by recovered evidence",'
                    '"factual_correctness":true,"required_information_complete":true,'
                    '"missing_information":""}'
                )
            ),
        ):
            final = await run_answer_judge(
                {
                    "messages": [
                        HumanMessage(content="What is the smoke free discount amount?"),
                        AIMessage(
                            content="The documents do not state a dollar amount for the discount."
                        ),
                        recovered["messages"][0],
                        recovered["messages"][1],
                        AIMessage(
                            content=(
                                "Smoke Free Discount = $79.60. The document does not "
                                "specify eligibility criteria or additional details."
                            )
                        ),
                    ],
                    "evidence_chunks": recovered["evidence_chunks"],
                    "cross_encoder_ranked": ranked,
                    "judge_retry_count": recovered["judge_retry_count"],
                }
            )
        self.assertEqual(final["judge_decision"], "PASS")
        self.assertTrue(final["judge_validated"])
        self.assertNotIn("messages", final)
        self.assertEqual(route_after_judge(final), END)

    async def test_retry_llm_fail_is_final_fail_with_fallback(self):
        with patch(
            "app.agents.answer_judge.judge_answer",
            new=AsyncMock(
                return_value=parse_verdict(
                    '{"decision":"FAIL","reason":"still unsupported",'
                    '"factual_correctness":false,"required_information_complete":false,'
                    '"missing_information":"amount"}'
                )
            ),
        ):
            result = await run_answer_judge(
                {
                    "messages": [
                        HumanMessage(content="What is the smoke free discount amount?"),
                        AIMessage(content="Smoke Free Discount = $79.60."),
                    ],
                    "evidence_chunks": [_chunk(1, "no dollar amounts listed")],
                    "judge_retry_count": 1,
                }
            )
        self.assertEqual(result["judge_decision"], "FAIL")
        self.assertFalse(result["judge_validated"])
        self.assertEqual(result["messages"][0].content, SAFE_FALLBACK)
        self.assertEqual(route_after_judge(result), END)

    async def test_initial_pass_ends_without_recovery(self):
        with patch(
            "app.agents.answer_judge.judge_answer",
            new=AsyncMock(
                return_value=parse_verdict(
                    '{"decision":"PASS","reason":"supported",'
                    '"factual_correctness":true,"required_information_complete":true,'
                    '"missing_information":""}'
                )
            ),
        ):
            result = await run_answer_judge(
                {
                    "messages": [
                        HumanMessage(content="What is the smoke free discount amount?"),
                        AIMessage(content="Smoke Free Discount = $79.60."),
                    ],
                    "evidence_chunks": [_chunk(1, "Smoke Free Discount 79.60")],
                    "cross_encoder_ranked": [_chunk(index) for index in range(1, 12)],
                    "judge_retry_count": 0,
                }
            )
        self.assertEqual(result["judge_decision"], "PASS")
        self.assertTrue(result["judge_validated"])
        self.assertNotIn("messages", result)
        self.assertEqual(route_after_judge({**result, "judge_retry_count": 0}), END)

    async def test_recovered_amount_can_pass(self):
        with patch(
            "app.agents.answer_judge.judge_answer",
            new=AsyncMock(
                return_value=parse_verdict(
                    '{"decision":"PASS","reason":"passage [2] states $500,000","missing_information":""}'
                )
            ),
        ):
            result = await run_answer_judge(
                {
                    "messages": [
                        HumanMessage(content="What liability amount does my home insurance cover?"),
                        AIMessage(
                            content="Family liability protection is $500,000 per occurrence."
                        ),
                    ],
                    "evidence_chunks": [
                        _chunk(13, "family liability protection can help protect you"),
                        _chunk(
                            7,
                            "family liability protection $ 500, 000 included",
                        ),
                    ],
                    "judge_retry_count": 1,
                }
            )
        self.assertEqual(result["judge_decision"], "PASS")
        self.assertTrue(result["judge_validated"])

    def test_recovery_tool_message_omits_internal_candidate_lists(self):
        ranked = [_chunk(index) for index in range(1, 11)]
        used = ranked[:5]
        result = recover_evidence(
            {
                "messages": [
                    HumanMessage(content="What is my coverage?"),
                    ToolMessage(
                        content=json.dumps(
                            {
                                "success": True,
                                "chunks": used,
                                "rrf_candidates": ranked,
                                "cross_encoder_ranked": ranked,
                            }
                        ),
                        name="search_knowledge_base",
                        tool_call_id="mandatory-search-knowledge-base",
                    ),
                ],
                "cross_encoder_ranked": ranked,
                "rrf_candidates": ranked,
                "evidence_chunks": used,
            }
        )
        payload = json.loads(result["messages"][1].content)
        self.assertNotIn("rrf_candidates", payload)
        self.assertNotIn("cross_encoder_ranked", payload)
        self.assertEqual(len(payload["chunks"]), 10)

    async def test_safe_incomplete_answer_retries_when_candidates_remain(self):
        unused = [_chunk(index) for index in range(1, 12)]
        unused[10]["chunk_index"] = 7
        unused[10]["content"] = "family liability protection $ 500, 000"
        with patch(
            "app.agents.answer_judge.judge_answer",
            new=AsyncMock(
                return_value=parse_verdict(
                    '{"decision":"PASS","reason":"safe fallback","missing_information":"",'
                    '"factual_correctness":true,"required_information_complete":true}'
                )
            ),
        ):
            result = await run_answer_judge(
                {
                    "messages": [
                        HumanMessage(
                            content=(
                                "What liability amount does my home insurance cover "
                                "for injuries or property damage to others?"
                            )
                        ),
                        AIMessage(
                            content=(
                                "The retrieved passages mention Family Liability Protection "
                                "but do not state a dollar amount."
                            )
                        ),
                    ],
                    "evidence_chunks": unused[:5],
                    "cross_encoder_ranked": unused,
                    "judge_retry_count": 0,
                }
            )
        self.assertEqual(result["judge_decision"], "RETRY")
        self.assertFalse(result["judge_validated"])

    async def test_safe_complete_answer_passes(self):
        with patch(
            "app.agents.answer_judge.judge_answer",
            new=AsyncMock(
                return_value=parse_verdict(
                    '{"decision":"PASS","reason":"amount in passage 2",'
                    '"factual_correctness":true,"required_information_complete":true,'
                    '"missing_information":""}'
                )
            ),
        ):
            result = await run_answer_judge(
                {
                    "messages": [
                        HumanMessage(
                            content="What liability amount does my home insurance cover?"
                        ),
                        AIMessage(
                            content="Family liability protection is $500,000 per occurrence."
                        ),
                    ],
                    "evidence_chunks": [
                        _chunk(13, "family liability protection can help protect you"),
                        _chunk(7, "family liability protection $ 500, 000 included"),
                    ],
                    "judge_retry_count": 1,
                }
            )
        self.assertEqual(result["judge_decision"], "PASS")
        self.assertTrue(result["judge_validated"])

    def test_recovery_reaches_chunk_at_cross_encoder_rank_11(self):
        ranked = [_chunk(200 + rank, f"rank {rank}") for rank in range(1, 21)]
        ranked[10]["chunk_index"] = 7
        ranked[10]["content"] = "family liability protection $ 500, 000"
        used = ranked[:5]
        extra = select_additional_chunks(ranked, used)
        indexes = [item["chunk_index"] for item in extra]
        self.assertIn(7, indexes)
        used_keys = {(item["source"], item["chunk_index"]) for item in used}
        for item in extra:
            self.assertNotIn((item["source"], item["chunk_index"]), used_keys)
        self.assertLessEqual(len(extra), 8)

    def test_recovery_excludes_already_used_chunks(self):
        ranked = [_chunk(index) for index in range(1, 16)]
        used = [ranked[0], ranked[10]]
        extra = select_additional_chunks(ranked, used)
        extra_indexes = {item["chunk_index"] for item in extra}
        self.assertNotIn(1, extra_indexes)
        self.assertNotIn(11, extra_indexes)


if __name__ == "__main__":
    unittest.main()
