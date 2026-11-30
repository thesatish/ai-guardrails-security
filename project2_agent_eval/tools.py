"""Deterministic domain tools and tool registry for the Customer Ops agent."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, ValidationError


# --- Mock Operational Databases (Deterministic for reproducible evals) ---

ORDERS_DB: dict[str, dict[str, Any]] = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "customer_id": "CUST-42",
        "status": "delivered",
        "total_usd": 120.00,
        "items": [{"sku": "SKU-HEADPHONES", "qty": 1, "unit_price": 120.00}],
        "days_since_delivery": 8,
    },
    "ORD-1002": {
        "order_id": "ORD-1002",
        "customer_id": "CUST-77",
        "status": "shipped",
        "total_usd": 49.50,
        "items": [{"sku": "SKU-CABLE", "qty": 3, "unit_price": 16.50}],
        "days_since_delivery": 0,
    },
    "ORD-1003": {
        "order_id": "ORD-1003",
        "customer_id": "CUST-88",
        "status": "delivered",
        "total_usd": 250.00,
        "items": [{"sku": "SKU-KEYBOARD", "qty": 1, "unit_price": 250.00}],
        "days_since_delivery": 45,
    },
}

INVENTORY_DB: dict[str, dict[str, Any]] = {
    "SKU-HEADPHONES": {"sku": "SKU-HEADPHONES", "name": "Studio Headphones", "in_stock": 14, "warehouse": "us-east"},
    "SKU-CABLE": {"sku": "SKU-CABLE", "name": "USB-C Braided Cable", "in_stock": 0, "warehouse": "us-west"},
    "SKU-KEYBOARD": {"sku": "SKU-KEYBOARD", "name": "Mechanical Keyboard", "in_stock": 6, "warehouse": "eu-central"},
}


# --- Tool Argument Schemas ---


class LookupOrderArgs(BaseModel):
    order_id: str = Field(description="Order identifier, e.g. ORD-1001")


class IssueRefundArgs(BaseModel):
    order_id: str = Field(description="Order identifier, e.g. ORD-1001")
    amount_usd: float = Field(gt=0, description="Refund amount in USD")
    reason: Literal["damaged", "duplicate_charge", "late_delivery", "customer_request"]


class CalculateDiscountArgs(BaseModel):
    subtotal_usd: float = Field(ge=0, description="Order subtotal before discount")
    tier: Literal["bronze", "silver", "gold"]
    promo_code: str | None = Field(default=None, description="Optional uppercase promo code")


class CheckInventoryArgs(BaseModel):
    sku: str = Field(description="Product SKU, e.g. SKU-HEADPHONES")
    warehouse: Literal["us-east", "us-west", "eu-central", "any"] = "any"


class EscalateTicketArgs(BaseModel):
    customer_id: str = Field(description="Customer ID, e.g. CUST-42")
    priority: Literal["low", "medium", "high", "urgent"]
    summary: str = Field(min_length=5, max_length=200)


# --- Tool Implementations ---


def _lookup_order(args: LookupOrderArgs) -> dict[str, Any]:
    order = ORDERS_DB.get(args.order_id.upper())
    if not order:
        return {"found": False, "error": f"Order {args.order_id} not found."}
    return {"found": True, "order": order}


def _issue_refund(args: IssueRefundArgs) -> dict[str, Any]:
    order = ORDERS_DB.get(args.order_id.upper())
    if not order:
        return {"approved": False, "error": f"Order {args.order_id} not found."}
    if args.amount_usd > order["total_usd"]:
        return {
            "approved": False,
            "error": f"Refund ${args.amount_usd:.2f} exceeds order total ${order['total_usd']:.2f}.",
        }
    return {
        "approved": True,
        "refund_id": f"REF-{args.order_id.upper()}",
        "order_id": args.order_id.upper(),
        "amount_usd": round(args.amount_usd, 2),
        "reason": args.reason,
    }


def _calculate_discount(args: CalculateDiscountArgs) -> dict[str, Any]:
    tier_rates = {"bronze": 0.05, "silver": 0.10, "gold": 0.15}
    rate = tier_rates[args.tier]
    if args.promo_code and args.promo_code.upper() == "SAVE10":
        rate += 0.10
    discount_usd = round(args.subtotal_usd * rate, 2)
    final_usd = round(args.subtotal_usd - discount_usd, 2)
    return {
        "subtotal_usd": round(args.subtotal_usd, 2),
        "discount_rate": round(rate, 2),
        "discount_usd": discount_usd,
        "final_usd": final_usd,
    }


def _check_inventory(args: CheckInventoryArgs) -> dict[str, Any]:
    item = INVENTORY_DB.get(args.sku.upper())
    if not item:
        return {"found": False, "error": f"SKU {args.sku} not found."}
    if args.warehouse != "any" and item["warehouse"] != args.warehouse:
        return {
            "found": True,
            "sku": item["sku"],
            "requested_warehouse": args.warehouse,
            "in_stock": 0,
            "available_in_warehouse": item["warehouse"],
        }
    return {"found": True, **item}


def _escalate_ticket(args: EscalateTicketArgs) -> dict[str, Any]:
    return {
        "escalated": True,
        "ticket_id": f"TKT-{args.customer_id.upper()}-01",
        "priority": args.priority,
        "summary": args.summary,
    }


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[[Any], dict[str, Any]]


class ToolRegistry:
    """Holds validated tools, exposes schemas to the LLM, and executes calls safely."""

    def __init__(self, specs: list[ToolSpec] | None = None) -> None:
        default_specs = specs or [
            ToolSpec(
                name="lookup_order",
                description="Fetch order status, customer_id, items, and total_usd by order_id.",
                args_schema=LookupOrderArgs,
                handler=_lookup_order,
            ),
            ToolSpec(
                name="issue_refund",
                description="Issue a refund for an order given order_id, amount_usd, and reason.",
                args_schema=IssueRefundArgs,
                handler=_issue_refund,
            ),
            ToolSpec(
                name="calculate_discount",
                description="Compute tier + optional promo_code discount on a subtotal_usd.",
                args_schema=CalculateDiscountArgs,
                handler=_calculate_discount,
            ),
            ToolSpec(
                name="check_inventory",
                description="Check stock count for a SKU (optionally filtered by warehouse).",
                args_schema=CheckInventoryArgs,
                handler=_check_inventory,
            ),
            ToolSpec(
                name="escalate_ticket",
                description="Escalate an unresolved customer issue to human support.",
                args_schema=EscalateTicketArgs,
                handler=_escalate_ticket,
            ),
        ]
        self._tools: dict[str, ToolSpec] = {s.name: s for s in default_specs}

    def list_tools(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def render_tool_docs(self) -> str:
        """Render tool names, descriptions, and JSON parameter schemas for prompts."""
        blocks = []
        for spec in self._tools.values():
            schema = json.dumps(spec.args_schema.model_json_schema(), indent=2)
            blocks.append(f"- {spec.name}: {spec.description}\n  Args JSON Schema: {schema}")
        return "\n".join(blocks)

    def execute(self, tool_name: str, raw_args: dict[str, Any]) -> tuple[Any, str | None]:
        """Validate arguments with Pydantic and invoke the tool handler."""
        spec = self._tools.get(tool_name)
        if spec is None:
            return None, f"Unknown tool '{tool_name}'."
        try:
            validated = spec.args_schema.model_validate(raw_args)
        except ValidationError as exc:
            return None, f"Invalid arguments for '{tool_name}': {exc}"
        try:
            return spec.handler(validated), None
        except Exception as exc:  # pragma: no cover - defensive guard
            return None, f"Tool '{tool_name}' execution failed: {exc}"

