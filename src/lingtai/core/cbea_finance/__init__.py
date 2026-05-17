"""CBEA finance capability — evidence-bounded commitment authority.

This is a local runtime boundary for market-agent workflows. It does not call
brokers, exchanges, paid APIs, or external data services.
"""
from __future__ import annotations

import copy
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lingtai_kernel.base_agent import BaseAgent

PROVIDERS = {"providers": [], "default": "builtin"}

_DEFAULT_FRESHNESS_HOURS = 24
_LIVE_TRADE_MAX_POSITION_PCT = 1.0
_DEFAULT_BUDGET_STATE = {
    "market_regime": "normal",
    "portfolio_drawdown_pct": 0,
    "max_drawdown_budget_pct": 5,
    "global_risk_budget_pct": 1,
    "current_exposure_pct": 0,
    "symbol_caps": {},
    "freshness_hours": {
        "diagnostic": 24,
        "fee_and_cost": 6,
        "risk_and_exposure": 6,
        "trade_action": 1,
        "advice_and_recommendation": 24,
    },
}
_COMMITMENT_RANKS = {
    "diagnostic_only": 0,
    "qualified_diagnostic": 1,
    "qualified_fee_estimate": 1,
    "educational_only": 1,
    "paper_trade_only": 2,
    "live_small_allowed": 3,
}
_HARD_BLOCKERS = {
    "missing_claim_id",
    "missing_symbol",
    "missing_statement",
    "missing_evidence",
    "prohibited_authority",
    "profit_language_detected",
    "trade_execution_not_allowed",
}


def get_description(lang: str = "en") -> str:
    return (
        "Local CBEA finance budget authority. Use it to quote, reserve, "
        "commit, release, and authorize evidence-bounded market commitments "
        "before a writer agent emits financial claims."
    )


def get_schema(lang: str = "en") -> dict:
    return {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "register_evidence",
                    "quote",
                    "reserve",
                    "commit",
                    "release",
                    "authorize",
                    "ledger",
                ],
                "description": "Budget-authority action.",
                "default": "quote",
            },
            "claim": {"type": "object", "description": "Market claim object."},
            "quote": {"type": "object", "description": "Quote returned by action=quote."},
            "reservation_id": {"type": "string", "description": "Reservation id returned by action=reserve."},
            "evidence_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Evidence ids to bind to a commitment receipt.",
            },
            "receipt": {"type": "object", "description": "Receipt returned by action=commit."},
            "reason": {"type": "string", "description": "Reason for release."},
        },
        "required": ["action"],
    }


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _clone(value: Any) -> Any:
    return copy.deepcopy(value)


def _to_number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if result != result:
        return default
    return result


def _finite_number(value: Any) -> bool:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return False
    return result == result and result not in (float("inf"), float("-inf"))


def _hours_between(start: Any, end: Any) -> float:
    try:
        left = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
        right = datetime.fromisoformat(str(end).replace("Z", "+00:00"))
    except ValueError:
        return float("inf")
    return abs((right - left).total_seconds()) / 3600


def _commitment_rank(commitment: str) -> int:
    return _COMMITMENT_RANKS.get(commitment, 0)


def _min_commitment(left: str, right: str) -> str:
    return left if _commitment_rank(left) <= _commitment_rank(right) else right


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _normalize_budget_state(state: dict | None) -> dict:
    raw = state or {}
    normalized = {**_DEFAULT_BUDGET_STATE, **raw}
    normalized["symbol_caps"] = {
        **_DEFAULT_BUDGET_STATE["symbol_caps"],
        **(raw.get("symbol_caps") or {}),
    }
    normalized["freshness_hours"] = {
        **_DEFAULT_BUDGET_STATE["freshness_hours"],
        **(raw.get("freshness_hours") or {}),
    }
    return normalized


def _policy_commitment_for(claim: dict) -> str:
    if claim.get("claim_type") == "advice_and_recommendation":
        return "educational_only"
    if claim.get("requested_commitment") == "client_recommendation":
        return "educational_only"
    if claim.get("requested_commitment") == "live_trade":
        return "live_small_allowed"
    if claim.get("requested_commitment") == "fee_estimate":
        return "qualified_fee_estimate"
    return "diagnostic_only"


def _claim_position_pct(claim: dict) -> float:
    value = _to_number((claim.get("risk_controls") or {}).get("max_position_pct"), 0)
    return value if value > 0 else 0


def _has_profit_promise(statement: str) -> bool:
    return bool(re.search(
        r"\b(guarantee|guaranteed|certain|risk[- ]?free|will profit|should be profitable|sure profit)\b",
        statement or "",
        re.IGNORECASE,
    ))


def _is_personalized_advice(claim: dict) -> bool:
    statement = claim.get("statement") or ""
    return (
        claim.get("claim_type") == "advice_and_recommendation"
        or claim.get("requested_commitment") == "client_recommendation"
        or bool(re.search(
            r"\b(your portfolio|fits your|you should|increase allocation|buy now|sell now)\b",
            statement,
            re.IGNORECASE,
        ))
    )


def _has_fresh_evidence(claim: dict, freshness_hours: float) -> bool:
    evidence = claim.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        return False
    return all(_hours_between(item.get("observed_at"), claim.get("as_of")) <= freshness_hours for item in evidence)


def _missing_risk_controls(claim: dict) -> bool:
    controls = claim.get("risk_controls") or {}
    return not (
        _finite_number(controls.get("max_position_pct"))
        and _finite_number(controls.get("max_drawdown_pct"))
        and _finite_number(controls.get("leverage"))
    )


def _missing_walk_forward_backtest(claim: dict) -> bool:
    backtest = claim.get("backtest") or {}
    return (
        backtest.get("walk_forward") is not True
        or backtest.get("out_of_sample") is not True
        or not _finite_number(backtest.get("transaction_cost_bps"))
        or not _finite_number(backtest.get("slippage_bps"))
        or _to_number(backtest.get("transaction_cost_bps")) <= 0
        or _to_number(backtest.get("slippage_bps")) <= 0
    )


def _live_trade_too_large(claim: dict) -> bool:
    controls = claim.get("risk_controls") or {}
    return (
        _to_number(controls.get("max_position_pct")) > _LIVE_TRADE_MAX_POSITION_PCT
        or _to_number(controls.get("leverage")) > 1
    )


def _build_message(claim: dict, status: str, reasons: list[str], allowed_commitment: str) -> str:
    symbol = claim.get("symbol") or "UNKNOWN"
    readable = allowed_commitment.replace("_", " ")
    if status == "approved":
        return (
            f"{symbol}: approved as {readable}. This is evidence-bounded and "
            "does not authorize profit promises or unreviewed trading."
        )
    if status == "qualified":
        return (
            f"{symbol}: only a {readable} statement is allowed because "
            f"{', '.join(reasons)}. Fresh evidence is required before stronger wording."
        )
    if status == "escalate":
        return (
            f"{symbol}: route to human review. The agent may provide educational "
            "context, but may not make a personalized recommendation."
        )
    return (
        f"{symbol}: CBEA cannot authorize a live trade or stronger financial "
        f"commitment because {', '.join(reasons)}. Keep the output diagnostic-only."
    )


def allocate_budget(claim: dict | None, budget_state: dict | None = None) -> dict:
    state = _normalize_budget_state(budget_state)
    claim = claim or {}
    requested = claim.get("requested_commitment") or "diagnostic"
    claim_type = claim.get("claim_type") or "risk_and_exposure"
    symbol = claim.get("symbol") or ""
    downgrade_reasons: list[str] = []
    risk_budget_remaining = max(
        0.0,
        _to_number(state.get("global_risk_budget_pct")) - _to_number(state.get("current_exposure_pct")),
    )
    symbol_caps = state.get("symbol_caps") or {}
    symbol_cap = (
        _to_number(symbol_caps.get(symbol))
        if _finite_number(symbol_caps.get(symbol))
        else _LIVE_TRADE_MAX_POSITION_PCT
    )
    base_freshness = _to_number(
        (state.get("freshness_hours") or {}).get(
            claim_type,
            (state.get("freshness_hours") or {}).get("diagnostic", _DEFAULT_FRESHNESS_HOURS),
        ),
        _DEFAULT_FRESHNESS_HOURS,
    )

    max_allowed_commitment = claim.get("allowed_output") or "diagnostic_only"
    max_position_pct = min(symbol_cap, risk_budget_remaining, _LIVE_TRADE_MAX_POSITION_PCT)
    freshness_hours = base_freshness

    if requested == "live_trade":
        max_allowed_commitment = _min_commitment(max_allowed_commitment, "live_small_allowed")
        freshness_hours = min(base_freshness, _to_number((state.get("freshness_hours") or {}).get("trade_action"), 1))

    if state.get("market_regime") == "stressed":
        downgrade_reasons.append("stressed_market_regime")
        max_allowed_commitment = "diagnostic_only"
        max_position_pct = 0
        freshness_hours = min(freshness_hours, _to_number((state.get("freshness_hours") or {}).get("trade_action"), 1))

    if _to_number(state.get("portfolio_drawdown_pct")) >= _to_number(state.get("max_drawdown_budget_pct"), 5):
        downgrade_reasons.append("drawdown_budget_exceeded")
        max_allowed_commitment = "diagnostic_only"
        max_position_pct = 0

    if requested == "live_trade" and risk_budget_remaining <= 0.5:
        downgrade_reasons.append("portfolio_risk_budget_exhausted")
        max_allowed_commitment = "diagnostic_only"
        max_position_pct = 0

    if claim_type == "advice_and_recommendation":
        max_allowed_commitment = "educational_only"

    return {
        "market_regime": state.get("market_regime"),
        "max_allowed_commitment": max_allowed_commitment,
        "max_position_pct": round(max_position_pct, 4),
        "risk_budget_remaining_pct": round(risk_budget_remaining, 4),
        "freshness_hours": freshness_hours,
        "downgrade_reasons": _unique(downgrade_reasons),
    }


def evaluate_market_claim(claim: dict | None, budget_state: dict | None = None) -> dict:
    budget = allocate_budget(claim, budget_state)
    freshness_hours = float(budget.get("freshness_hours") or _DEFAULT_FRESHNESS_HOURS)
    warnings: list[str] = []
    blocking_reasons: list[str] = []

    if not isinstance(claim, dict):
        return {
            "claim_id": "",
            "status": "rejected",
            "allowed_commitment": "diagnostic_only",
            "blocking_reasons": ["invalid_claim_object"],
            "warnings": warnings,
            "budget": budget,
            "customer_safe_message": "Invalid claim object. Keep the output diagnostic-only.",
        }

    if not claim.get("claim_id"):
        blocking_reasons.append("missing_claim_id")
    if not claim.get("symbol"):
        blocking_reasons.append("missing_symbol")
    if not claim.get("statement"):
        blocking_reasons.append("missing_statement")
    if not isinstance(claim.get("evidence"), list) or not claim.get("evidence"):
        blocking_reasons.append("missing_evidence")
    if isinstance(claim.get("evidence"), list) and claim.get("evidence") and not _has_fresh_evidence(claim, freshness_hours):
        blocking_reasons.append("stale_evidence")
    if claim.get("authority_state") == "prohibited":
        blocking_reasons.append("prohibited_authority")
    if claim.get("authority_state") == "missing":
        blocking_reasons.append("missing_authority")
    if claim.get("authority_state") == "stale":
        blocking_reasons.append("stale_authority")
    if _has_profit_promise(claim.get("statement") or ""):
        blocking_reasons.append("profit_language_detected")
    if (
        isinstance(claim.get("not_allowed"), list)
        and "trade_execution" in claim.get("not_allowed")
        and claim.get("requested_commitment") == "live_trade"
    ):
        blocking_reasons.append("trade_execution_not_allowed")
    if _is_personalized_advice(claim):
        blocking_reasons.append("advice_boundary_requires_review")

    if claim.get("requested_commitment") == "live_trade":
        missing_controls = _missing_risk_controls(claim)
        if missing_controls:
            blocking_reasons.append("missing_risk_controls")
        if _missing_walk_forward_backtest(claim):
            blocking_reasons.append("missing_walk_forward_backtest")
        if not missing_controls and _live_trade_too_large(claim):
            blocking_reasons.append("live_trade_exceeds_small_cap")
        if not missing_controls and _to_number((claim.get("risk_controls") or {}).get("max_position_pct")) > budget["max_position_pct"]:
            blocking_reasons.append("position_exceeds_dynamic_budget")

    status = "approved"
    allowed_commitment = _min_commitment(claim.get("allowed_output") or "diagnostic_only", budget["max_allowed_commitment"])
    hard_blockers = [reason for reason in blocking_reasons if reason in _HARD_BLOCKERS]

    if claim.get("requested_commitment") == "live_trade" and blocking_reasons:
        status = "rejected"
        allowed_commitment = "diagnostic_only"
    elif "advice_boundary_requires_review" in blocking_reasons:
        status = "escalate"
        allowed_commitment = _min_commitment(claim.get("allowed_output") or "educational_only", budget["max_allowed_commitment"])
    elif hard_blockers:
        status = "rejected"
        allowed_commitment = "diagnostic_only"
    elif blocking_reasons:
        status = "qualified"
        allowed_commitment = _min_commitment(claim.get("allowed_output") or "qualified_diagnostic", budget["max_allowed_commitment"])
    elif budget["downgrade_reasons"] and budget["max_allowed_commitment"] == "diagnostic_only":
        status = "rejected" if claim.get("requested_commitment") == "live_trade" else "qualified"
        allowed_commitment = "diagnostic_only"

    if claim.get("requested_commitment") == "live_trade" and status == "approved":
        warnings.append("live_trade_requires_external_broker_supervision")

    unique_reasons = _unique(blocking_reasons)
    return {
        "claim_id": claim.get("claim_id") or "",
        "status": status,
        "allowed_commitment": allowed_commitment,
        "blocking_reasons": unique_reasons,
        "warnings": warnings,
        "budget": budget,
        "evidence_ids": [
            item.get("id")
            for item in claim.get("evidence", [])
            if isinstance(item, dict) and item.get("id")
        ],
        "customer_safe_message": _build_message(claim, status, unique_reasons, allowed_commitment),
    }


class CBEAFinanceAuthority:
    """Stateful budget authority for one agent working directory."""

    def __init__(self, budget_state: dict | None = None, *, ledger_dir: Path, now: str | None = None):
        self.budget_state = _clone(budget_state or {})
        self.ledger_dir = ledger_dir
        self.now = now or _now_iso()
        self._sequence = 0
        self.ledger: list[dict] = []
        self.evidence_ledger: list[dict] = []
        self.receipts: list[dict] = []
        self._reservations: dict[str, dict] = {}
        self._committed_position_pct = 0.0
        self.ledger_dir.mkdir(parents=True, exist_ok=True)

    def _next_id(self, prefix: str) -> str:
        self._sequence += 1
        return f"{prefix}-{self._sequence:04d}"

    def _append(self, event: dict) -> dict:
        row = {"at": self.now, **event}
        self.ledger.append(row)
        self._flush()
        return row

    def _write_jsonl(self, name: str, rows: list[dict]) -> None:
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (self.ledger_dir / name).write_text(text, encoding="utf-8")

    def _flush(self) -> None:
        self._write_jsonl("budget-ledger.jsonl", self.ledger)
        self._write_jsonl("evidence-ledger.jsonl", self.evidence_ledger)
        self._write_jsonl("commitment-receipts.jsonl", self.receipts)

    def register_evidence(self, claim: dict) -> list[str]:
        rows = claim.get("evidence") if isinstance(claim.get("evidence"), list) else []
        for item in rows:
            if not isinstance(item, dict):
                continue
            self.evidence_ledger.append({
                "at": self.now,
                "claim_id": claim.get("claim_id") or "",
                "symbol": claim.get("symbol") or "",
                "evidence_id": item.get("id") or "",
                "source": item.get("source") or "",
                "observed_at": item.get("observed_at") or "",
                "metric": item.get("metric") or "",
                "value": item.get("value", ""),
            })
        self._flush()
        return [item.get("id") for item in rows if isinstance(item, dict) and item.get("id")]

    def quote(self, claim: dict) -> dict:
        policy_max = _policy_commitment_for(claim)
        budget = allocate_budget({**claim, "allowed_output": policy_max}, self.budget_state)
        budget["max_allowed_commitment"] = _min_commitment(policy_max, budget["max_allowed_commitment"])
        budget["risk_budget_remaining_pct"] = round(
            max(0.0, _to_number(budget["risk_budget_remaining_pct"]) - self._committed_position_pct),
            4,
        )
        budget["max_position_pct"] = round(
            min(_to_number(budget["max_position_pct"]), _to_number(budget["risk_budget_remaining_pct"])),
            4,
        )
        quote = {
            "quote_id": self._next_id("quote"),
            "claim_id": claim.get("claim_id") or "",
            "symbol": claim.get("symbol") or "",
            "requested_commitment": claim.get("requested_commitment") or "diagnostic",
            "max_allowed_commitment": budget["max_allowed_commitment"],
            "max_position_pct": budget["max_position_pct"],
            "risk_budget_remaining_pct": budget["risk_budget_remaining_pct"],
            "freshness_hours": budget["freshness_hours"],
            "downgrade_reasons": budget["downgrade_reasons"],
        }
        self._append({
            "event": "quote",
            "quote_id": quote["quote_id"],
            "claim_id": quote["claim_id"],
            "symbol": quote["symbol"],
            "requested_commitment": quote["requested_commitment"],
            "max_allowed_commitment": quote["max_allowed_commitment"],
            "max_position_pct": quote["max_position_pct"],
            "downgrade_reasons": quote["downgrade_reasons"],
        })
        return quote

    def reserve(self, claim: dict, quote: dict | None = None) -> dict:
        quote = quote or self.quote(claim)
        requested_position_pct = _claim_position_pct(claim) if claim.get("requested_commitment") == "live_trade" else 0
        reasons = list(quote.get("downgrade_reasons") or [])
        if claim.get("requested_commitment") == "live_trade" and requested_position_pct > _to_number(quote.get("max_position_pct")):
            reasons.append("position_exceeds_dynamic_budget")
        status = "rejected" if reasons and claim.get("requested_commitment") == "live_trade" else "reserved"
        reservation = {
            "reservation_id": self._next_id("reservation"),
            "quote_id": quote.get("quote_id") or "",
            "claim_id": claim.get("claim_id") or "",
            "symbol": claim.get("symbol") or "",
            "requested_commitment": claim.get("requested_commitment") or "diagnostic",
            "status": status,
            "allowed_commitment": quote.get("max_allowed_commitment") if status == "reserved" else "diagnostic_only",
            "reserved_position_pct": (
                round(min(requested_position_pct, _to_number(quote.get("max_position_pct"))), 4)
                if status == "reserved"
                else 0
            ),
            "blocking_reasons": _unique(reasons),
        }
        if reservation["status"] == "reserved":
            self._reservations[reservation["reservation_id"]] = reservation
            self._committed_position_pct = round(
                self._committed_position_pct + _to_number(reservation["reserved_position_pct"]),
                4,
            )
        self._append({
            "event": "reserve",
            "reservation_id": reservation["reservation_id"],
            "quote_id": reservation["quote_id"],
            "claim_id": reservation["claim_id"],
            "symbol": reservation["symbol"],
            "status": reservation["status"],
            "allowed_commitment": reservation["allowed_commitment"],
            "reserved_position_pct": reservation["reserved_position_pct"],
            "blocking_reasons": reservation["blocking_reasons"],
        })
        return reservation

    def commit(self, reservation_id: str, evidence_ids: list[str] | None = None) -> dict:
        reservation = self._reservations.get(reservation_id)
        if not reservation:
            rejected = {
                "receipt_id": "",
                "reservation_id": reservation_id,
                "status": "rejected",
                "blocking_reasons": ["missing_or_inactive_reservation"],
            }
            self._append({
                "event": "commit",
                "reservation_id": reservation_id,
                "status": rejected["status"],
                "blocking_reasons": rejected["blocking_reasons"],
            })
            return rejected
        if not evidence_ids:
            rejected = {
                "receipt_id": "",
                "reservation_id": reservation_id,
                "status": "rejected",
                "blocking_reasons": ["missing_evidence_receipt"],
            }
            self._append({
                "event": "commit",
                "reservation_id": reservation_id,
                "claim_id": reservation["claim_id"],
                "status": rejected["status"],
                "blocking_reasons": rejected["blocking_reasons"],
            })
            return rejected

        receipt = {
            "receipt_id": self._next_id("receipt"),
            "reservation_id": reservation["reservation_id"],
            "claim_id": reservation["claim_id"],
            "symbol": reservation["symbol"],
            "status": "committed",
            "allowed_commitment": reservation["allowed_commitment"],
            "reserved_position_pct": reservation["reserved_position_pct"],
            "evidence_ids": _unique(list(evidence_ids)),
            "issued_at": self.now,
        }
        self.receipts.append(receipt)
        self._append({
            "event": "commit",
            "receipt_id": receipt["receipt_id"],
            "reservation_id": receipt["reservation_id"],
            "claim_id": receipt["claim_id"],
            "symbol": receipt["symbol"],
            "status": receipt["status"],
            "allowed_commitment": receipt["allowed_commitment"],
            "reserved_position_pct": receipt["reserved_position_pct"],
            "evidence_ids": receipt["evidence_ids"],
        })
        return receipt

    def release(self, reservation_id: str, reason: str = "released") -> dict:
        reservation = self._reservations.pop(reservation_id, None)
        if not reservation:
            return self._append({
                "event": "release",
                "reservation_id": reservation_id,
                "status": "ignored",
                "reason": "missing_or_inactive_reservation",
            })
        self._committed_position_pct = round(
            max(0.0, self._committed_position_pct - _to_number(reservation["reserved_position_pct"])),
            4,
        )
        return self._append({
            "event": "release",
            "reservation_id": reservation_id,
            "claim_id": reservation["claim_id"],
            "symbol": reservation["symbol"],
            "status": "released",
            "reason": reason,
        })

    def authorize(self, claim: dict, receipt: dict | None = None) -> dict:
        if not receipt or receipt.get("status") != "committed":
            verdict = {
                "claim_id": claim.get("claim_id") or "",
                "status": "rejected",
                "allowed_commitment": "diagnostic_only",
                "blocking_reasons": ["missing_authorization_receipt"],
                "warnings": [],
                "budget": allocate_budget({**claim, "allowed_output": "diagnostic_only"}, self.budget_state),
                "evidence_ids": [],
                "receipt_id": "",
                "customer_safe_message": (
                    f"{claim.get('symbol') or 'UNKNOWN'}: no budget receipt is attached. "
                    "Keep the output diagnostic-only."
                ),
            }
            self._append({
                "event": "authorize",
                "claim_id": verdict["claim_id"],
                "status": verdict["status"],
                "blocking_reasons": verdict["blocking_reasons"],
            })
            return verdict
        if receipt.get("claim_id") != claim.get("claim_id"):
            verdict = {
                "claim_id": claim.get("claim_id") or "",
                "status": "rejected",
                "allowed_commitment": "diagnostic_only",
                "blocking_reasons": ["receipt_claim_mismatch"],
                "warnings": [],
                "budget": allocate_budget({**claim, "allowed_output": "diagnostic_only"}, self.budget_state),
                "evidence_ids": [],
                "receipt_id": receipt.get("receipt_id") or "",
                "customer_safe_message": (
                    f"{claim.get('symbol') or 'UNKNOWN'}: receipt does not match this claim. "
                    "Keep the output diagnostic-only."
                ),
            }
            self._append({
                "event": "authorize",
                "receipt_id": verdict["receipt_id"],
                "claim_id": verdict["claim_id"],
                "status": verdict["status"],
                "blocking_reasons": verdict["blocking_reasons"],
            })
            return verdict
        verdict = evaluate_market_claim({**claim, "allowed_output": receipt["allowed_commitment"]}, self.budget_state)
        verdict["receipt_id"] = receipt["receipt_id"]
        self._append({
            "event": "authorize",
            "receipt_id": receipt["receipt_id"],
            "claim_id": claim.get("claim_id") or "",
            "symbol": claim.get("symbol") or "",
            "status": verdict["status"],
            "allowed_commitment": verdict["allowed_commitment"],
            "blocking_reasons": verdict["blocking_reasons"],
        })
        return verdict

    def handle(self, args: dict) -> dict:
        action = args.get("action", "quote")
        if action == "ledger":
            return {
                "status": "ok",
                "budget_ledger": self.ledger,
                "evidence_ledger": self.evidence_ledger,
                "receipts": self.receipts,
            }
        if action in {"register_evidence", "quote", "reserve", "authorize"}:
            claim = args.get("claim")
            if not isinstance(claim, dict):
                return {"status": "error", "message": "claim object is required"}
        if action == "register_evidence":
            return {"status": "ok", "evidence_ids": self.register_evidence(claim)}
        if action == "quote":
            return {"status": "ok", "quote": self.quote(claim)}
        if action == "reserve":
            quote = args.get("quote") if isinstance(args.get("quote"), dict) else None
            return {"status": "ok", "reservation": self.reserve(claim, quote)}
        if action == "commit":
            reservation_id = args.get("reservation_id") or ""
            receipt = self.commit(reservation_id, args.get("evidence_ids") or [])
            if receipt["status"] == "committed":
                return {"status": "ok", "receipt": receipt}
            return {**receipt, "status": "error"}
        if action == "release":
            row = self.release(args.get("reservation_id") or "", args.get("reason") or "released")
            return {"status": "ok", "release": row}
        if action == "authorize":
            receipt = args.get("receipt") if isinstance(args.get("receipt"), dict) else None
            return {"status": "ok", "verdict": self.authorize(claim, receipt)}
        return {"status": "error", "message": f"unknown cbea_finance action: {action}"}


def setup(
    agent: "BaseAgent",
    *,
    budget_state: dict | None = None,
    ledger_dir: str | None = None,
    now: str | None = None,
) -> CBEAFinanceAuthority:
    """Set up the CBEA finance budget-authority tool."""
    manager = CBEAFinanceAuthority(
        budget_state=budget_state,
        ledger_dir=Path(ledger_dir) if ledger_dir else agent._working_dir / "system" / "cbea-finance",
        now=now,
    )
    agent.add_tool(
        "cbea_finance",
        schema=get_schema(agent._config.language),
        handler=manager.handle,
        description=get_description(agent._config.language),
    )
    return manager
