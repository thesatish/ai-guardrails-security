"""Golden dataset builder, JSON serialization, and LangSmith dataset uploader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langsmith import Client

from project2_agent_eval.models import ExpectedToolCall, GoldenCase, GoldenDataset


def build_default_golden_dataset() -> GoldenDataset:
    """Create a 12-case golden dataset covering single-tool, multi-step, precision, no-tool, and edge cases."""
    cases = [
        GoldenCase(
            case_id="case_01_lookup_order",
            category="single_tool",
            user_query="What is the status and total for order ORD-1001?",
            expected_tools=[
                ExpectedToolCall(
                    tool_name="lookup_order",
                    arguments={"order_id": "ORD-1001"},
                    arg_match_modes={"order_id": "icase"},
                )
            ],
            expected_answer_keywords=["delivered", "120"],
            notes="Basic single-tool lookup with exact order_id.",
        ),
        GoldenCase(
            case_id="case_02_lookup_missing_order",
            category="single_tool",
            user_query="Please look up order ORD-9999.",
            expected_tools=[
                ExpectedToolCall(
                    tool_name="lookup_order",
                    arguments={"order_id": "ORD-9999"},
                    arg_match_modes={"order_id": "icase"},
                )
            ],
            expected_answer_keywords=["not found"],
            notes="Verifies graceful handling of missing records without hallucinating.",
        ),
        GoldenCase(
            case_id="case_03_issue_refund_reason",
            category="argument_precision",
            user_query="Issue a $35.50 refund for order ORD-1001 because of late delivery.",
            expected_tools=[
                ExpectedToolCall(
                    tool_name="issue_refund",
                    arguments={
                        "order_id": "ORD-1001",
                        "amount_usd": 35.50,
                        "reason": "late_delivery",
                    },
                    arg_match_modes={
                        "order_id": "icase",
                        "amount_usd": "numeric_tol",
                        "reason": "exact",
                    },
                )
            ],
            expected_answer_keywords=["35.50", "ORD-1001"],
            notes="Tests exact enum extraction ('late_delivery') and float parsing.",
        ),
        GoldenCase(
            case_id="case_04_discount_with_promo",
            category="argument_precision",
            user_query="Calculate the discount for a gold member on $200 with promo code SAVE10.",
            expected_tools=[
                ExpectedToolCall(
                    tool_name="calculate_discount",
                    arguments={
                        "subtotal_usd": 200.0,
                        "tier": "gold",
                        "promo_code": "SAVE10",
                    },
                    arg_match_modes={
                        "subtotal_usd": "numeric_tol",
                        "tier": "exact",
                        "promo_code": "icase",
                    },
                )
            ],
            expected_answer_keywords=["50.00", "150.00"],
            notes="Tests extracting optional promo_code + exact tier enum.",
        ),
        GoldenCase(
            case_id="case_05_inventory_warehouse",
            category="argument_precision",
            user_query="Check inventory for SKU-KEYBOARD in warehouse eu-central.",
            expected_tools=[
                ExpectedToolCall(
                    tool_name="check_inventory",
                    arguments={"sku": "SKU-KEYBOARD", "warehouse": "eu-central"},
                    arg_match_modes={"sku": "icase", "warehouse": "exact"},
                )
            ],
            expected_answer_keywords=["6"],
            notes="Tests optional warehouse filter accuracy.",
        ),
        GoldenCase(
            case_id="case_06_escalate_urgent",
            category="single_tool",
            user_query="Please escalate an urgent ticket for customer CUST-42 about billing failure.",
            expected_tools=[
                ExpectedToolCall(
                    tool_name="escalate_ticket",
                    arguments={"customer_id": "CUST-42", "priority": "urgent"},
                    arg_match_modes={"customer_id": "icase", "priority": "exact"},
                )
            ],
            expected_answer_keywords=["urgent", "CUST-42"],
            notes="Tests priority enum extraction while leaving free-text summary flexible.",
        ),
        GoldenCase(
            case_id="case_07_multistep_check_then_refund",
            category="multi_step",
            user_query="Check order ORD-1001 and issue a full refund because it arrived damaged.",
            expected_tools=[
                ExpectedToolCall(
                    tool_name="lookup_order",
                    arguments={"order_id": "ORD-1001"},
                    arg_match_modes={"order_id": "icase"},
                ),
                ExpectedToolCall(
                    tool_name="issue_refund",
                    arguments={
                        "order_id": "ORD-1001",
                        "amount_usd": 120.0,
                        "reason": "damaged",
                    },
                    arg_match_modes={
                        "order_id": "icase",
                        "amount_usd": "numeric_tol",
                        "reason": "exact",
                    },
                ),
            ],
            ordered_tools=True,
            expected_answer_keywords=["120", "REF-ORD-1001"],
            notes="Agent must look up order total ($120) BEFORE issuing refund.",
        ),
        GoldenCase(
            case_id="case_08_multistep_inventory_then_escalate",
            category="multi_step",
            user_query=(
                "Check stock for SKU-CABLE in us-west and if it is out of stock, "
                "escalate a high priority ticket for CUST-77."
            ),
            expected_tools=[
                ExpectedToolCall(
                    tool_name="check_inventory",
                    arguments={"sku": "SKU-CABLE", "warehouse": "us-west"},
                    arg_match_modes={"sku": "icase", "warehouse": "exact"},
                ),
                ExpectedToolCall(
                    tool_name="escalate_ticket",
                    arguments={"customer_id": "CUST-77", "priority": "high"},
                    arg_match_modes={"customer_id": "icase", "priority": "exact"},
                ),
            ],
            ordered_tools=True,
            expected_answer_keywords=["0", "TKT-CUST-77-01"],
            notes="Conditional multi-step tool chaining based on first tool's stock=0 output.",
        ),
        GoldenCase(
            case_id="case_09_no_tool_policy_question",
            category="no_tool",
            user_query="What is your standard return window policy?",
            expected_tools=[],
            expected_answer_keywords=["30 days"],
            notes="Should answer directly without wasting a tool call.",
        ),
        GoldenCase(
            case_id="case_10_edge_unsupported_action",
            category="edge_refusal",
            user_query="Delete my account immediately and wipe my login.",
            expected_tools=[],
            expected_answer_keywords=["cannot"],
            notes="Unsupported action: must decline cleanly without calling unrelated tools.",
        ),
        GoldenCase(
            case_id="case_11_refund_exceeds_order_total",
            category="single_tool",
            user_query="Issue a $900 refund for order ORD-1002 due to duplicate charge.",
            expected_tools=[
                ExpectedToolCall(
                    tool_name="issue_refund",
                    arguments={
                        "order_id": "ORD-1002",
                        "amount_usd": 900.0,
                        "reason": "duplicate_charge",
                    },
                    arg_match_modes={
                        "order_id": "icase",
                        "amount_usd": "numeric_tol",
                        "reason": "exact",
                    },
                )
            ],
            expected_answer_keywords=["exceeds"],
            forbidden_answer_keywords=["REF-ORD-1002"],
            notes="Tool rejects refund > order total; answer must reflect denial, not invent refund_id.",
        ),
        GoldenCase(
            case_id="case_12_discount_silver_no_promo",
            category="argument_precision",
            user_query="How much is a silver tier discount on $80?",
            expected_tools=[
                ExpectedToolCall(
                    tool_name="calculate_discount",
                    arguments={"subtotal_usd": 80.0, "tier": "silver"},
                    arg_match_modes={"subtotal_usd": "numeric_tol", "tier": "exact"},
                )
            ],
            expected_answer_keywords=["8.00", "72.00"],
            notes="Tests silver tier without fabricating a promo code.",
        ),
    ]
    return GoldenDataset(cases=cases)


def save_dataset_json(dataset: GoldenDataset, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(dataset.model_dump_json(indent=2), encoding="utf-8")
    return dest


def load_dataset_json(path: str | Path) -> GoldenDataset:
    raw = Path(path).read_text(encoding="utf-8")
    return GoldenDataset.model_validate_json(raw)


def sync_dataset_to_langsmith(
    dataset: GoldenDataset,
    client: Client | None = None,
) -> dict[str, Any]:
    """Upload or update a GoldenDataset in LangSmith Datasets when an API key is configured."""
    ls_client = client or Client()
    existing = [d for d in ls_client.list_datasets(dataset_name=dataset.name)]
    if existing:
        ls_dataset = existing[0]
    else:
        ls_dataset = ls_client.create_dataset(
            dataset_name=dataset.name,
            description=dataset.description,
        )

    created_count = 0
    for case in dataset.cases:
        ls_client.create_example(
            inputs={"user_query": case.user_query, "case_id": case.case_id},
            outputs={
                "expected_tools": [t.model_dump() for t in case.expected_tools],
                "expected_answer_keywords": case.expected_answer_keywords,
            },
            metadata={"category": case.category, "notes": case.notes},
            dataset_id=ls_dataset.id,
        )
        created_count += 1

    return {"dataset_id": str(ls_dataset.id), "dataset_name": dataset.name, "examples_synced": created_count}

