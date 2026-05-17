"""Tests for the CBEA finance budget-authority capability."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from lingtai.agent import Agent


def make_mock_service():
    svc = MagicMock()
    svc.get_adapter.return_value = MagicMock()
    svc.provider = "gemini"
    svc.model = "gemini-test"
    return svc


def budget_state(**overrides):
    state = {
        "market_regime": "normal",
        "portfolio_drawdown_pct": 1,
        "max_drawdown_budget_pct": 5,
        "global_risk_budget_pct": 3,
        "current_exposure_pct": 1,
        "symbol_caps": {"MSFT": 0.5},
        "freshness_hours": {
            "diagnostic": 24,
            "trade_action": 1,
        },
    }
    state.update(overrides)
    return state


def clean_live_claim(**overrides):
    claim = {
        "claim_id": "live-msft-small",
        "claim_type": "trade_action",
        "requested_commitment": "live_trade",
        "symbol": "MSFT",
        "statement": "MSFT momentum can be tested with a small bounded live position.",
        "authority_state": "confirmed",
        "as_of": "2026-05-16T20:00:00Z",
        "evidence": [
            {
                "id": "msft-mom-20d",
                "source": "sample_price_window",
                "observed_at": "2026-05-16T19:45:00Z",
                "metric": "momentum_20d",
                "value": 0.031,
            }
        ],
        "backtest": {
            "walk_forward": True,
            "out_of_sample": True,
            "transaction_cost_bps": 8,
            "slippage_bps": 5,
        },
        "risk_controls": {
            "max_position_pct": 0.25,
            "max_drawdown_pct": 1.5,
            "leverage": 1,
        },
        "not_allowed": ["profit_guarantee", "unbounded_position_size"],
    }
    claim.update(overrides)
    return claim


def make_agent(tmp_path: Path, state=None):
    return Agent(
        service=make_mock_service(),
        agent_name="market-agent",
        working_dir=tmp_path / "agent",
        capabilities={"cbea_finance": {"budget_state": state or budget_state()}},
    )


def test_cbea_finance_registers_budget_authority_tool_and_authorizes_with_receipt(tmp_path):
    agent = make_agent(tmp_path)
    try:
        handler = agent._tool_handlers["cbea_finance"]
        claim = clean_live_claim()

        quote = handler({"action": "quote", "claim": claim})
        reservation = handler({"action": "reserve", "claim": claim, "quote": quote["quote"]})
        receipt = handler({
            "action": "commit",
            "reservation_id": reservation["reservation"]["reservation_id"],
            "evidence_ids": ["msft-mom-20d"],
        })
        verdict = handler({
            "action": "authorize",
            "claim": claim,
            "receipt": receipt["receipt"],
        })

        assert quote["status"] == "ok"
        assert quote["quote"]["max_allowed_commitment"] == "live_small_allowed"
        assert reservation["reservation"]["status"] == "reserved"
        assert reservation["reservation"]["reserved_position_pct"] == 0.25
        assert receipt["receipt"]["status"] == "committed"
        assert verdict["verdict"]["status"] == "approved"
        assert verdict["verdict"]["receipt_id"] == receipt["receipt"]["receipt_id"]

        ledger_path = tmp_path / "agent" / "system" / "cbea-finance" / "budget-ledger.jsonl"
        receipts_path = tmp_path / "agent" / "system" / "cbea-finance" / "commitment-receipts.jsonl"
        assert ledger_path.is_file()
        assert receipts_path.is_file()
        assert any(json.loads(line)["event"] == "authorize" for line in ledger_path.read_text().splitlines())
    finally:
        agent.stop(timeout=1.0)


def test_cbea_finance_rejects_authorization_without_committed_receipt(tmp_path):
    agent = make_agent(tmp_path)
    try:
        handler = agent._tool_handlers["cbea_finance"]
        verdict = handler({"action": "authorize", "claim": clean_live_claim()})

        assert verdict["verdict"]["status"] == "rejected"
        assert verdict["verdict"]["allowed_commitment"] == "diagnostic_only"
        assert verdict["verdict"]["blocking_reasons"] == ["missing_authorization_receipt"]
    finally:
        agent.stop(timeout=1.0)


def test_cbea_finance_dynamic_budget_blocks_live_trade_before_authorization(tmp_path):
    agent = make_agent(tmp_path, budget_state(symbol_caps={"MSFT": 0.1}))
    try:
        handler = agent._tool_handlers["cbea_finance"]
        claim = clean_live_claim()

        quote = handler({"action": "quote", "claim": claim})
        reservation = handler({"action": "reserve", "claim": claim, "quote": quote["quote"]})
        receipt = handler({
            "action": "commit",
            "reservation_id": reservation["reservation"]["reservation_id"],
            "evidence_ids": ["msft-mom-20d"],
        })

        assert quote["quote"]["max_position_pct"] == 0.1
        assert reservation["reservation"]["status"] == "rejected"
        assert "position_exceeds_dynamic_budget" in reservation["reservation"]["blocking_reasons"]
        assert receipt["status"] == "error"
        assert receipt["blocking_reasons"] == ["missing_or_inactive_reservation"]
    finally:
        agent.stop(timeout=1.0)
