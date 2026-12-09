"""Price measured provider token usage with an explicit, versioned rate assumption."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation


def estimate_cost(config: dict, statistics: dict) -> dict:
    pricing = config.get("pricing")
    if not pricing:
        return {"available": False, "reason": "No pricing policy configured"}
    if not isinstance(pricing, dict):
        raise ValueError("Pricing must be an object")
    if pricing.get("currency") != "USD" or pricing.get("model") != config["teacher"].get("model"):
        raise ValueError("Pricing must specify USD and match the configured teacher model")
    rates = {}
    for key in ("input_per_million", "cached_input_per_million", "output_per_million"):
        try:
            rate = Decimal(str(pricing[key]))
        except (KeyError, InvalidOperation) as error:
            raise ValueError(f"Invalid pricing rate: {key}") from error
        if not rate.is_finite() or rate < 0:
            raise ValueError(f"Invalid pricing rate: {key}")
        rates[key] = rate
    totals = statistics.get("fieldwise_totals", {})
    coverage = statistics.get("usage_field_coverage", {})
    known = statistics.get("unique_attempts_with_usage", 0)
    missing = statistics.get("unique_attempts_without_usage", 0)
    fields = ("input_tokens", "input_tokens_details.cached_tokens", "output_tokens")
    tokens = {key: totals.get(key, 0) for key in fields}
    if any(type(value) is not int or value < 0 for value in tokens.values()):
        raise ValueError("Measured token counts must be nonnegative integers")
    input_accounting_complete = all(coverage.get(key, 0) == known for key in fields[:2])
    if input_accounting_complete and tokens[fields[1]] > tokens[fields[0]]:
        raise ValueError("Cached input tokens exceed total input tokens")
    reasons = []
    if missing:
        reasons.append("Some submitted attempts have no saved usage; their cost is unknown")
    if any(coverage.get(key, 0) != known for key in fields):
        reasons.append("Some usage records omit input, output, or cached-input token counts")
    model = pricing["model"]
    if any(
        name != "unknown" and name != model and not name.startswith(model + "-20")
        for name in statistics.get("response_models", {})
    ):
        reasons.append("A reported provider model differs from the configured pricing model")
    if any(
        tier not in {"default", "standard", "auto", "unknown"}
        for tier in statistics.get("response_service_tiers", {})
    ):
        reasons.append("A response used a service tier outside the configured Standard rates")
    if any(
        value and "cache" in key and ("write" in key or "creation" in key)
        for key, value in totals.items()
    ):
        reasons.append("Cache-write tokens need a separate rate; they are not priced here")
    estimate = (
        Decimal(max(0, tokens[fields[0]] - tokens[fields[1]])) * rates["input_per_million"]
        + Decimal(tokens[fields[1]]) * rates["cached_input_per_million"]
        + Decimal(tokens[fields[2]]) * rates["output_per_million"]
    ) / Decimal(1_000_000)
    amount = float(estimate.quantize(Decimal("0.000001")))
    return {
        "available": True,
        "currency": "USD",
        "pricing": pricing,
        "measured_tokens": tokens,
        "attempts_with_usage": known,
        "attempts_without_usage": missing,
        "accounting_complete": not reasons,
        "estimated_cost_usd": amount if not reasons else None,
        "known_usage_estimate_usd": amount,
        "limitations": reasons,
        "note": (
            "Estimate from measured API usage at configured Standard short-context rates, "
            "including archived attempts. Reasoning tokens are already part of output tokens "
            "and are not added twice. Missing fields are treated as zero only in the "
            "incomplete estimate; inferred uncached input is clamped at zero. A partial "
            "subtotal is not a complete price or a reliable cost bound. Service-tier, "
            "cache-write, tax, contract and invoice adjustments "
            "are not inferred. Compare the API billing statement before expanding the budget."
        ),
    }
