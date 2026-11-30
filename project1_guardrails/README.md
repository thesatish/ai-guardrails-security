# Project 1 — Guardrails-Enabled AI Chatbot

A hands-on, modular implementation of the six core LLM guardrail pillars—built transparently with Python + Pydantic so you can inspect every stage in the pipeline.

## Architecture

```
User Input
  │
  ▼
1. Input Validation        (validators.py)  ─ NFKC normalize, strip zero-width/control chars, length & flood bounds
  ▼
2. Input Moderation        (moderation.py)  ─ Hard blocks (self-harm, weapons, exploits) & soft disclaimers
  ▼
3. Injection Detection     (injection.py)   ─ Direct overrides, jailbreaks, delimiters, base64, indirect RAG scan
  ▼
4. PII Masking             (pii.py)         ─ Email, SSN, Luhn-checked Credit Card, API keys, Phone, IP -> Vault/Redact
  ▼
5. LLM + Structured Loop   (structured.py)  ─ Schema enforcement + automatic validation-error repair retries
  ▼
6. Output Validation       (validators.py)  ─ Empty check, canary token trap, system-prompt & secret leak detection
  ▼
7. Output Moderation       (moderation.py)  ─ Post-generation policy check
  ▼
8. Output PII Scrubbing    (pii.py)         ─ Defense-in-depth scrub (or optional vault restoration)
  ▼
ChatResult (response_text + structured_data + full trace)
```

## Quick Start

Run the automated test suite:
```bash
.venv/bin/pytest
```

Run the 7-scenario demo tour (deterministic Mock LLM):
```bash
.venv/bin/python -m project1_guardrails.cli --demo
```

Run the demo or interactive chat against your local Ollama `qwen3:4b` model:
```bash
.venv/bin/python -m project1_guardrails.cli --demo --ollama
.venv/bin/python -m project1_guardrails.cli --ollama
.venv/bin/python -m project1_guardrails.cli --ollama --structured
```

