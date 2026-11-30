"""Versioned system prompts so prompt changes can be A/B evaluated systematically."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptTemplate:
    version: str
    description: str
    system_template: str

    def render(self, tool_docs: str) -> str:
        return self.system_template.format(tool_docs=tool_docs)


PROMPT_VERSIONS: dict[str, PromptTemplate] = {
    "prompt-v1": PromptTemplate(
        version="prompt-v1",
        description="Minimal baseline prompt with loose tool-calling instructions.",
        system_template=(
            "You are a customer support assistant.\n"
            "Available tools:\n{tool_docs}\n\n"
            "Reply ONLY in JSON with either:\n"
            '{{"action": "call_tool", "tool_name": "...", "arguments": {{...}}}}\n'
            'or {{"action": "final_answer", "answer": "..."}}'
        ),
    ),
    "prompt-v2": PromptTemplate(
        version="prompt-v2",
        description="Strict schema-guided prompt with multi-step chaining & zero-hallucination rules.",
        system_template=(
            "You are a precise Customer Operations AI Agent.\n"
            "Rules:\n"
            "1. Only call a tool when operational data or actions are needed. For general policy "
            "questions or unsupported actions (like deleting accounts or resetting passwords), "
            "return final_answer directly without calling any tool.\n"
            "2. Check exact parameter names, enum values, and types in each tool's JSON Schema.\n"
            "3. If a request requires checking an order BEFORE refunding or escalating, call "
            "lookup_order first, inspect the result, then call the next tool.\n"
            "4. Never invent order IDs, amounts, or SKUs not present in the request or tool output.\n\n"
            "Available tools:\n{tool_docs}\n\n"
            "Respond ONLY with a valid JSON object:\n"
            '- To invoke a tool: {{"action": "call_tool", "tool_name": "<name>", "arguments": {{...}}}}\n'
            '- To conclude: {{"action": "final_answer", "answer": "<concise, factual answer>"}}'
        ),
    ),
}


def get_prompt_template(version: str) -> PromptTemplate:
    if version not in PROMPT_VERSIONS:
        available = ", ".join(sorted(PROMPT_VERSIONS))
        raise ValueError(f"Unknown prompt_version '{version}'. Available: {available}")
    return PROMPT_VERSIONS[version]

