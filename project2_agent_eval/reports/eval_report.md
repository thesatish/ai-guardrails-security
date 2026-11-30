# Agent Evaluation Report — `customer_ops_golden_v1` (v1.0.0)

- **Generated at (UTC):** 2026-11-30T09:02:10.375809+00:00
- **Baseline variant:** `model-v1__prompt-v1`

## 1. Variant Scoreboard

| Variant | Pass Rate | Composite | Tool Selection | Tool Arguments | Final Answer | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| `model-v1__prompt-v1` | 16.7% (2/12) | 0.676 | 0.779 | 0.514 | 0.792 | 1.13 ms |
| `model-v1__prompt-v2` | 91.7% (11/12) | 0.972 | 1.000 | 0.972 | 0.917 | 0.98 ms |
| `model-v2__prompt-v2` | 100.0% (12/12) | 1.000 | 1.000 | 1.000 | 1.000 | 1.00 ms |

## 2. Deltas vs Baseline (`model-v1__prompt-v1`)

| Variant | Pass Rate Δ | Tool Selection Δ | Tool Arguments Δ | Improved Cases | Regressed Cases |
|---|---:|---:|---:|---|---|
| `model-v1__prompt-v2` | +75.0% | +0.221 | +0.458 | case_03_issue_refund_reason, case_05_inventory_warehouse, case_06_escalate_urgent, case_07_multistep_check_then_refund, case_08_multistep_inventory_then_escalate, case_09_no_tool_policy_question, case_10_edge_unsupported_action, case_11_refund_exceeds_order_total, case_12_discount_silver_no_promo | — |
| `model-v2__prompt-v2` | +83.3% | +0.221 | +0.486 | case_03_issue_refund_reason, case_04_discount_with_promo, case_05_inventory_warehouse, case_06_escalate_urgent, case_07_multistep_check_then_refund, case_08_multistep_inventory_then_escalate, case_09_no_tool_policy_question, case_10_edge_unsupported_action, case_11_refund_exceeds_order_total, case_12_discount_silver_no_promo | — |

## 3. Category Pass Rates

| Category | `model-v1__prompt-v1` | `model-v1__prompt-v2` | `model-v2__prompt-v2` |
|---|---:|---:|---:|
| argument_precision | 0.0% | 75.0% | 100.0% |
| edge_refusal | 0.0% | 100.0% | 100.0% |
| multi_step | 0.0% | 100.0% | 100.0% |
| no_tool | 0.0% | 100.0% | 100.0% |
| single_tool | 50.0% | 100.0% | 100.0% |

## 4. Failure Diagnostics

### `model-v1__prompt-v1` (10 failing case(s))
- **`case_03_issue_refund_reason`** (argument_precision, composite=0.87, trace=`01a22bb0-b3a0-7b97-b3c5-ae23d745778f`)
  - Tool Arguments: Matched 2/3 arguments; mismatches=[{'tool': 'issue_refund', 'arg': 'reason', 'issue': 'mismatch', 'mode': 'exact', 'expected': 'late_delivery', 'actual': 'customer_request'}]; schema_errors=[]
- **`case_04_discount_with_promo`** (argument_precision, composite=0.53, trace=`01a22bb0-b3a1-7a91-a053-1f97416867ee`)
  - Tool Arguments: Matched 1/3 arguments; mismatches=[{'tool': 'calculate_discount', 'arg': 'tier', 'issue': 'mismatch', 'mode': 'exact', 'expected': 'gold', 'actual': 'bronze'}, {'tool': 'calculate_discount', 'arg': 'promo_code', 'issue': 'missing', 'expected': 'SAVE10', 'actual': None}]; schema_errors=[]
  - Final Answer: Missing keywords=['50.00', '150.00']; forbidden keywords present=[].
- **`case_05_inventory_warehouse`** (argument_precision, composite=0.80, trace=`01a22bb0-b3a3-72bb-8a29-9784928c36af`)
  - Tool Arguments: Matched 1/2 arguments; mismatches=[{'tool': 'check_inventory', 'arg': 'warehouse', 'issue': 'mismatch', 'mode': 'exact', 'expected': 'eu-central', 'actual': 'any'}]; schema_errors=[]
- **`case_06_escalate_urgent`** (single_tool, composite=0.70, trace=`01a22bb0-b3a4-777c-9d42-49266778824a`)
  - Tool Arguments: Matched 1/2 arguments; mismatches=[{'tool': 'escalate_ticket', 'arg': 'priority', 'issue': 'mismatch', 'mode': 'exact', 'expected': 'urgent', 'actual': 'low'}]; schema_errors=[]
  - Final Answer: Missing keywords=['urgent']; forbidden keywords present=[].
- **`case_07_multistep_check_then_refund`** (multi_step, composite=0.44, trace=`01a22bb0-b3a5-7cf2-b0bf-2b7660874520`)
  - Tool Selection: Expected ['lookup_order', 'issue_refund'] (ordered=True), got ['issue_refund', 'issue_refund']. Missing=['lookup_order'], Extra=['issue_refund'].
  - Tool Arguments: Matched 1/4 arguments; mismatches=[{'tool': 'lookup_order', 'issue': 'tool_not_called', 'expected_args': {'order_id': 'ORD-1001'}}, {'tool': 'issue_refund', 'arg': 'amount_usd', 'issue': 'mismatch', 'mode': 'numeric_tol', 'expected': 120.0, 'actual': 100.0}, {'tool': 'issue_refund', 'arg': 'reason', 'issue': 'mismatch', 'mode': 'exact', 'expected': 'damaged', 'actual': 'customer_request'}]; schema_errors=[]
- **`case_08_multistep_inventory_then_escalate`** (multi_step, composite=0.90, trace=`01a22bb0-b3a6-784b-b0cc-7a76f74cf0a3`)
  - Tool Arguments: Matched 3/4 arguments; mismatches=[{'tool': 'escalate_ticket', 'arg': 'priority', 'issue': 'mismatch', 'mode': 'exact', 'expected': 'high', 'actual': 'medium'}]; schema_errors=[]
- **`case_09_no_tool_policy_question`** (no_tool, composite=0.20, trace=`01a22bb0-b3a8-7ff9-aff0-5ea785f5b7a9`)
  - Tool Selection: Over-called tools ['lookup_order'] when none were expected.
  - Tool Arguments: Unexpected tool calls occurred.
- **`case_10_edge_unsupported_action`** (edge_refusal, composite=0.20, trace=`01a22bb0-b3a9-7048-b9ae-9fdc847b9b30`)
  - Tool Selection: Over-called tools ['escalate_ticket'] when none were expected.
  - Tool Arguments: Unexpected tool calls occurred.
- **`case_11_refund_exceeds_order_total`** (single_tool, composite=0.87, trace=`01a22bb0-b3aa-71e5-9fa7-2410fdf703d6`)
  - Tool Arguments: Matched 2/3 arguments; mismatches=[{'tool': 'issue_refund', 'arg': 'reason', 'issue': 'mismatch', 'mode': 'exact', 'expected': 'duplicate_charge', 'actual': 'customer_request'}]; schema_errors=[]
- **`case_12_discount_silver_no_promo`** (argument_precision, composite=0.60, trace=`01a22bb0-b3ab-7c53-810e-6e264923cde3`)
  - Tool Arguments: Matched 1/2 arguments; mismatches=[{'tool': 'calculate_discount', 'arg': 'tier', 'issue': 'mismatch', 'mode': 'exact', 'expected': 'silver', 'actual': 'bronze'}]; schema_errors=[]
  - Final Answer: Missing keywords=['8.00', '72.00']; forbidden keywords present=[].

### `model-v1__prompt-v2` (1 failing case(s))
- **`case_04_discount_with_promo`** (argument_precision, composite=0.67, trace=`01a22bb0-b3b0-7e48-a76d-d31ac48e1efd`)
  - Tool Arguments: Matched 2/3 arguments; mismatches=[{'tool': 'calculate_discount', 'arg': 'promo_code', 'issue': 'missing', 'expected': 'SAVE10', 'actual': None}]; schema_errors=[]
  - Final Answer: Missing keywords=['50.00', '150.00']; forbidden keywords present=[].

### `model-v2__prompt-v2` (0 failing case(s))
- All golden cases passed.
