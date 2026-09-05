"""
Turns an evidence package (from evidence_builder.py) into human-readable
explanation text. Same model, same prompt template, called once per
audience -- the only thing that changes between calls is which evidence
package gets substituted in.

The prompt is deliberately restrictive: cite only the evidence provided,
never introduce a reason not listed. This is a soft guarantee (an LLM can
still hallucinate around instructions) layered ON TOP of the hard guarantee
that already happened upstream in evidence_builder.py -- a restricted
feature was never given to this function to begin with, so no prompt
engineering here can leak what it was never handed.

Requires: GROQ_API_KEY set as an environment variable (or in a .env file
loaded via python-dotenv).

Run a quick manual test:
    python -m src.api.llm_explainer
"""

import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

# gpt-oss models are Groq's current recommended replacement for the
# deprecated llama-3.1/3.3 lines (deprecated June 2026). 20b is fast/cheap,
# good for this use case; swap to 120b if explanations feel too shallow.
MODEL_NAME = "openai/gpt-oss-20b"

SYSTEM_PROMPT = """You are explaining a fraud-risk decision made by an automated payment risk system. You will be given a fixed list of evidence items -- these are the ONLY facts about this transaction you are allowed to reference.

Strict rules, no exceptions:
1. Every claim you make must cite one of the evidence items provided. Do not introduce any reason, signal, or explanation that is not explicitly in the evidence list.
2. Do not guess at, infer, or invent additional context beyond what's given (no assumptions about the merchant, the customer, or the payment beyond the listed evidence).
3. If the evidence list is short or feels incomplete, say so plainly rather than filling the gap with a plausible-sounding but unlisted reason.
4. Keep the explanation factual and neutral in tone -- this is a risk assessment, not an accusation.
5. {audience_instruction}
"""

AUDIENCE_INSTRUCTIONS = {
    "user": (
        "Write for the MERCHANT whose transaction this is. Use plain, non-technical language. "
        "Be direct about what happened (was it cleared, flagged, or sent for review) and why, "
        "using only the qualitative descriptions given (e.g. 'higher than usual') -- never invent "
        "specific numbers, thresholds, or technical detail beyond what's provided. Keep it to 2-4 sentences."
    ),
    "evaluator": (
        "Write for an INTERNAL FRAUD ANALYST reviewing this case. Be precise and technical -- reference "
        "the exact values and attribution weights given. Explain the reasoning an analyst would need to "
        "make a final call. You may be more detailed and use technical language freely. Aim for a short paragraph."
    ),
}


def _render_evidence_text(evidence_package, audience):
    items = evidence_package["items"] if isinstance(evidence_package, dict) else evidence_package
    lines = []
    for item in items:
        direction = item["contribution_direction"]
        if audience == "user":
            detail = item.get("band") or item.get("value", "n/a")
        else:
            detail = f"raw_value={item.get('raw_value')}, attribution_weight={item.get('attribution_value'):.3f}"
        lines.append(f"- {item['label']}: {detail} ({direction} the risk assessment)")
    return "\n".join(lines)


def generate_explanation(evidence_package, audience, decision_label, client=None):
    """
    evidence_package: output of build_evidence_package(..., audience=audience)
        -- MUST be built with the matching audience; this function has no
        way to detect a mismatched package, so the caller owns that guarantee.
    audience: "user" or "evaluator"
    decision_label: e.g. "auto_flag", "escalate", "auto_clear" -- what the
        system actually decided, given as context (not evidence to weigh)
    """
    if audience not in AUDIENCE_INSTRUCTIONS:
        raise ValueError(f"audience must be 'user' or 'evaluator', got {audience!r}")

    if client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY not set. Set it as an environment variable or in a .env file."
            )
        client = Groq(api_key=api_key)

    evidence_text = _render_evidence_text(evidence_package, audience)
    signal_note = evidence_package.get("signal_note") if isinstance(evidence_package, dict) else None
    system_prompt = SYSTEM_PROMPT.format(audience_instruction=AUDIENCE_INSTRUCTIONS[audience])

    note_block = f"\n{signal_note}\n" if signal_note else ""

    user_prompt = f"""System decision: {decision_label}

Evidence (the ONLY facts you may reference):
{evidence_text}
{note_block}
Write the explanation now."""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,  # low but not zero -- some phrasing variety is fine, factual drift is not
        max_tokens=450 if audience == "user" else 800,  # gpt-oss models spend part of this budget
                                                           # on internal reasoning tokens (see reasoning_effort
                                                           # below) before writing the visible answer, so this
                                                           # needs real headroom beyond just the answer's own length
        reasoning_effort="low",  # gpt-oss-20b/120b default to "medium" reasoning effort, and those reasoning
                                   # tokens count against max_tokens -- at medium effort with a tight budget,
                                   # the model can burn the ENTIRE budget on reasoning and emit zero visible
                                   # content (finish_reason="length", empty message). "low" leaves enough
                                   # room for both reasoning and an actual answer.
    )
    content = response.choices[0].message.content
    if not content or not content.strip():
        # an empty SUCCESSFUL response is not a success -- silently returning
        # "" renders as invisible blank space in the UI, indistinguishable
        # from "the page is broken" with no error to debug from. Treat it
        # as a failure explicitly so the caller's error handling catches it.
        raise RuntimeError(
            f"LLM returned an empty response for audience={audience}, "
            f"decision={decision_label} (finish_reason="
            f"{response.choices[0].finish_reason if response.choices else '?'})"
        )
    return content


if __name__ == "__main__":
    # quick manual smoke test with a hand-built evidence package, so this
    # doesn't require the full model pipeline just to check the API call works
    sample_evidence_user = [
        {"feature": "amount", "label": "transaction amount", "contribution_direction": "increased", "band": "much higher than usual"},
        {"feature": "user_txn_count_1h", "label": "recent transaction frequency (last hour)", "contribution_direction": "increased", "band": "higher than usual"},
        {"feature": "merchant_category", "label": "merchant category", "contribution_direction": "increased", "value": "electronics"},
    ]
    sample_evidence_evaluator = [
        {"feature": "amount_zscore_vs_merchant_baseline", "label": "amount deviation from merchant baseline", "contribution_direction": "increased", "raw_value": 4.2, "attribution_value": 1.15},
        {"feature": "shared_device_count_network", "label": "shared_device_count_network", "contribution_direction": "increased", "raw_value": 3, "attribution_value": 0.87},
    ]

    print("=== USER explanation ===")
    print(generate_explanation(sample_evidence_user, "user", "escalate"))
    print()
    print("=== EVALUATOR explanation ===")
    print(generate_explanation(sample_evidence_evaluator, "evaluator", "escalate"))