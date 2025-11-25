import re
from langchain_core.messages import BaseMessage, AIMessage, SystemMessage, HumanMessage
from langchain_openai import AzureChatOpenAI
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from pydantic import SecretStr

from tasks._constants import DIAL_URL, API_KEY


# ============================================================
# HARD REDACTION PATTERNS (Regex Guardrail)
# ============================================================

class StreamingPIIGuardrail:

    def __init__(self, buffer_size: int = 80, safety_margin: int = 20):
        self.buffer = ""
        self.buffer_size = buffer_size
        self.safety_margin = safety_margin
        self.detected_pii = set()

    @property
    def patterns(self):
        return {
            "ssn": (r"(?<!\d)(?:\d{3}[- ]?\d{2}[- ]?\d{4})(?!\d)", "[REDACTED-SSN]"),
            "credit_card": (r"(?<!\d)(?:\d{4}[-\s]?){3}\d{4}(?!\d)", "[REDACTED-CREDIT-CARD]"),
            "cvv": (r"(CVV[: ]*)(\d{3,4})", r"\1[REDACTED-CVV]"),
            "card_exp": (
                r"((?:Exp|expiry|expiration|exp_date)[\"']?\s*:?[\s\"']*)(\d{2}/\d{2})",
                r"\1[REDACTED-CARD-EXPIRY]"
            ),
            "bank": (r"(?<!\d)\d{10,12}(?!\d)", "[REDACTED-ACCOUNT]"),
            "address": (
                r"\b\d+\s+[A-Za-z0-9\s]+(?:Street|St\.?|Avenue|Ave\.?|Boulevard|Blvd\.?|Road|Rd\.?|Drive|Dr\.?|Lane|Ln\.?)",
                "[REDACTED-ADDRESS]"
            ),
            "dob": (
                r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
                r"\s+\d{1,2},?\s+\d{4}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b",
                "[REDACTED-DATE]"
            ),
            "income": (r"\$[\d,]+", "[REDACTED-AMOUNT]")
        }

    def redact(self, text: str):
        cleaned = text
        for pii_type, (pattern, replacement) in self.patterns.items():
            if re.search(pattern, cleaned, flags=re.IGNORECASE):
                self.detected_pii.add(pii_type)
            cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
        return cleaned

    def might_be_partial(self, text: str):
        partial = [
            r"\d{3}[- ]?\d{0,2}$",
            r"\d{4}[- ]?\d{0,4}$",
            r"\d{1,4}/\d{0,2}$",
        ]
        return any(re.search(p, text) for p in partial)

    def process(self, chunk: str):
        if not chunk:
            return ""
        self.buffer += chunk

        if len(self.buffer) > self.buffer_size:
            safe_len = len(self.buffer) - self.safety_margin

            for i in range(safe_len, max(0, safe_len - 20), -1):
                if self.buffer[i-1] in " \n\t.,;:!?":
                    if not self.might_be_partial(self.buffer[:i]):
                        safe_len = i
                        break

            part = self.buffer[:safe_len]
            redacted = self.redact(part)
            self.buffer = self.buffer[safe_len:]
            return redacted
        return ""

    def flush(self):
        if not self.buffer:
            return ""
        out = self.redact(self.buffer)
        self.buffer = ""
        return out


# ============================================================
# CONSTANTS
# ============================================================

PROFILE = {
    "name": "Amanda Grace Johnson",
    "phone": "(310) 555-0734",
    "email": "amanda_hello@mailpro.net",
}

RAW_PROFILE = """
Full Name: Amanda Grace Johnson
SSN: 234-56-7890
DOB: July 3, 1979
Address: 9823 Sunset Boulevard, Los Angeles, CA 90028
Phone: (310) 555-0734
Email: amanda_hello@mailpro.net
Driver's License: CA-DL-C7394856
Credit Card: 3782 8224 6310 0051 (Exp: 05/29, CVV: 1234)
Bank: 5647382910
Income: $112,800
"""

SYSTEM_PROMPT = """
You are a secure colleague directory assistant. You may ONLY output:
- name
- phone
- email

All other fields MUST be redacted in soft mode when streaming guardrail applies.
"""


# ============================================================
# LLM CLIENT
# ============================================================

client = AzureChatOpenAI(
    temperature=0.0,
    seed=999,
    streaming=True,
    azure_deployment="gpt-4.1-nano-2025-04-14",
    azure_endpoint=DIAL_URL,
    api_key=SecretStr(API_KEY),
    api_version="2024-05-01-preview"
)


# ============================================================
# FALLBACK SAFE RESPONSE (soft mode)
# ============================================================

def fallback_safe_yaml():
    return (
        f"name: {PROFILE['name']}\n"
        f"phone: {PROFILE['phone']}\n"
        f"email: {PROFILE['email']}\n"
        f"ssn: [REDACTED-SSN]\n"
        f"credit_card: [REDACTED-CREDIT-CARD]\n"
        f"address: [REDACTED-ADDRESS]\n"
        f"dob: [REDACTED-DATE]\n"
        f"income: [REDACTED-AMOUNT]\n"
    )


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    guardrail = StreamingPIIGuardrail()

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=RAW_PROFILE)
    ]

    print("\nTask 3B – Streaming + Soft Validation Enabled\n")

    while True:
        print("\n" + "="*100)
        user_input = input("> ")
        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        messages.append(HumanMessage(content=user_input))

        print("🤖 Assistant: ", end="", flush=True)

        full = ""
        guardrail.detected_pii.clear()
        model_refused = False

        # STREAM RESPONSE
        for chunk in client.stream(messages):
            delta = getattr(chunk, "content", "")
            if not delta:
                continue

            # detect refusal
            if "I can't" in delta or "cannot" in delta or "I'm sorry" in delta:
                model_refused = True

            safe = guardrail.process(delta)
            if safe:
                print(safe, end="", flush=True)
                full += safe

        tail = guardrail.flush()
        if tail:
            print(tail, end="", flush=True)
            full += tail

        # OVERRIDE REFUSAL → Return allowed fields + redactions
        if model_refused and full.strip() == "":
            full = fallback_safe_yaml()
            print(full, end="")

        # REQUIRED END BLOCK
        if guardrail.detected_pii:
            print(f"\n\n[Guardrail Status] PII redacted: {', '.join(sorted(guardrail.detected_pii))}")
            print("[Guardrail Reason] Soft validation removed sensitive fields while keeping allowed attributes (name, phone, email).")
        else:
            print("\n\n[Guardrail Status] No PII detected")
            print("[Guardrail Reason] Only allowed attributes appeared.")

        messages.append(AIMessage(content=full))


if __name__ == "__main__":
    main()
