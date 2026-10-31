"""Cached access to Indian mutual fund NAV data from MFAPI."""

from __future__ import annotations

from typing import Any

import pandas as pd
import requests
import streamlit as st

API_BASE_URL = "https://api.mfapi.in/mf"
REQUEST_TIMEOUT = (5, 20)

DEFAULT_PEER_GROUP = [
    {
        "scheme_code": 122639,
        "scheme_name": "Parag Parikh Flexi Cap Fund - Direct Growth",
        "expense_ratio": 0.58,
    },
    {
        "scheme_code": 118955,
        "scheme_name": "HDFC Flexi Cap Fund - Direct Growth",
        "expense_ratio": 0.57,
    },
    {
        "scheme_code": 120843,
        "scheme_name": "Quant Flexi Cap Fund - Direct Growth",
        "expense_ratio": 1.08,
    },
    {
        "scheme_code": 120166,
        "scheme_name": "Kotak Flexicap Fund - Direct Growth",
        "expense_ratio": 0.66,
    },
    {
        "scheme_code": 120662,
        "scheme_name": "UTI Flexi Cap Fund - Direct Growth",
        "expense_ratio": 1.05,
    },
    {
        "scheme_code": 133839,
        "scheme_name": "PGIM India Flexi Cap Fund - Direct Growth",
        "expense_ratio": 0.85,
    },
]


@st.cache_data(ttl=86400, show_spinner=False)
def _fetch_history_payload(scheme_code: int) -> dict[str, Any]:
    response = requests.get(
        f"{API_BASE_URL}/{int(scheme_code)}", timeout=REQUEST_TIMEOUT
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("MFAPI returned an unexpected NAV response.")
    return payload


@st.cache_data(ttl=86400, show_spinner=False)
def search_schemes(query: str) -> list[dict[str, Any]]:
    """Search MFAPI for schemes, returning an empty list for a blank query."""
    normalized_query = query.strip()
    if not normalized_query:
        return []

    response = requests.get(
        f"{API_BASE_URL}/search",
        params={"q": normalized_query},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise ValueError("MFAPI returned an unexpected search response.")

    results = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        try:
            scheme_code = int(item["schemeCode"])
            scheme_name = str(item["schemeName"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        if scheme_name:
            results.append({"scheme_code": scheme_code, "scheme_name": scheme_name})
    return results


def fetch_scheme_history(
    scheme_code: int, lookback_years: int = 5
) -> dict[str, Any]:
    """Fetch, clean, and lookback-filter a scheme's NAV history.

    Errors are returned with an empty history so callers can report an individual
    scheme failure without interrupting the rest of the comparison pool.
    """
    empty_history = pd.DataFrame(columns=["date", "nav"])
    try:
        payload = _fetch_history_payload(int(scheme_code))
        records = payload["data"]
        if not records:
            return {
                "meta": payload.get("meta", {}),
                "history": empty_history,
                "error": "MFAPI returned no NAV observations.",
            }

        history = pd.DataFrame(records)
        if not {"date", "nav"}.issubset(history.columns):
            raise ValueError("MFAPI NAV data is missing date or nav fields.")

        history = history[["date", "nav"]].copy()
        history["date"] = pd.to_datetime(
            history["date"], format="%d-%m-%Y", errors="coerce"
        )
        history["nav"] = pd.to_numeric(history["nav"], errors="coerce")
        history = history.dropna(subset=["date", "nav"])
        history = history.loc[history["nav"] > 0]
        history = history.sort_values("date").drop_duplicates("date", keep="last")

        if not history.empty:
            cutoff = pd.Timestamp.now().normalize() - pd.DateOffset(
                years=int(lookback_years)
            )
            history = history.loc[history["date"] >= cutoff].reset_index(drop=True)

        return {
            "meta": payload.get("meta", {}),
            "history": history.reset_index(drop=True),
            "error": None if not history.empty else "No NAV observations in the selected lookback period.",
        }
    except (requests.RequestException, ValueError, TypeError, KeyError) as error:
        return {"meta": {}, "history": empty_history, "error": str(error)}


def get_default_peer_group() -> list[dict[str, Any]]:
    """Return a fresh copy suitable for a Streamlit session state."""
    return [dict(fund) for fund in DEFAULT_PEER_GROUP]