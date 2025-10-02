# -*- coding: utf-8 -*-
"""
19th Hole Challenge – Forensic Finance Dashboard (Pilot @ DUB T1)
Multi-month projections + Partners/Grants + Adaptive rules + Scenarios + Waterfall + Sensitivity + Excel export
Tested for Python 3.10 / Streamlit 1.50+

Last updated: 2025-10-02
- Fixed KPI int formatting (no ':s')
- Replaced all dataframe width=None -> use_container_width=True
- Added LEO Feasibility P&L toggle; grants cash now included in Net Cash
- Safer Month-1 KPI calculation
"""

from __future__ import annotations
import io
from dataclasses import dataclass, asdict
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Configure Streamlit early
st.set_page_config(page_title="19HC – Finance Dashboard", layout="wide")

# ----------------------------
# Helpers & defaults
# ----------------------------
VAT_DEFAULT = 0.23
CORP_TAX_DEFAULT = 0.125
WEEKS_PER_MONTH = 4.33

def eur(x: float) -> str:
    """Format numbers as € with sensible decimals."""
    try:
        x = float(x)
        return f"€{x:,.0f}" if abs(x) >= 100 else f"€{x:,.2f}"
    except Exception:
        return "€0.00"

def nzf(x) -> float:
    """Null -> zero, return float."""
    try:
        return float(x) if x is not None else 0.0
    except Exception:
        return 0.0

def month_index(start_ym: str, n_months: int) -> Tuple[pd.DatetimeIndex, np.ndarray]:
    """
    start_ym: 'YYYY-MM'
    returns month starts + days_in_month array (float)
    """
    idx = pd.date_range(start=pd.to_datetime(start_ym, format="%Y-%m"), periods=n_months, freq='MS')
    days = idx.days_in_month.values.astype(float)
    return idx, days

# ----------------------------
# Data models
# ----------------------------
@dataclass
class Core:
    start_ym: str = "2026-03"    # default per latest assumption
    months: int = 12
    plays_per_day: float = 150.0
    arpp_incl_vat: float = 9.60
    sponsorship_monthly: float = 6000.0
    other_income_monthly: float = 0.0
    open_hours_per_day: float = 12.0
    vat_rate: float = VAT_DEFAULT
    corp_tax_rate: float = CORP_TAX_DEFAULT

@dataclass
class Costs:
    staffing_monthly_base: float = 13720.0
    avg_hourly_cost: float = 14.5
    amb_rate: float = 16.0
    pl_el_insurance: float = 450.0
    consumables_monthly_base: float = 400.0
    av_spares_monthly_base: float = 300.0
    connectivity_backup_5g: float = 50.0
    other_fixed_opex: float = 1500.0
    prize_premium_per_play: float = 1.00
    capex_total: float = 32000.0
    capex_month: int = 1
    capex_depr_months: int = 36

@dataclass
class Partners:
    # Payments partner
    pp_enabled: bool = False
    pp_zero_fee_cap_month: float = 0.0
    pp_mdr_base: float = 0.029     # conservative blended baseline incl. fixed-fee effects
    pp_mdr_reduced: float = 0.005  # reduced rate within cap
    # Prize underwriting
    prize_sponsor_enabled: bool = False
    # Equipment / OPEX offsets
    capex_offset_amount: float = 8000.0
    capex_offset_month: int = 1
    consumables_cover_pct: float = 0.0   # 0–1.0
    av_spares_offset_pct: float = 0.0    # 0–1.0
    # Ambassador sponsor
    amb_hours_per_month: float = 0.0
    amb_rate: float = 16.0
    # Connectivity sponsor
    backup_connectivity_free: bool = False
    # Staffing flex (manual; adaptive may overwrite)
    shoulder_hours_reduced_per_week: float = 0.0

@dataclass
class DAA:
    daa_pct_ticket: float = 0.10
    exclude_sponsor_from_rent: bool = True
    daa_sponsor_pct: float = 0.00
    daa_mag_monthly: float = 0.0
    relief_amount: float = 0.0
    relief_start_month: int = 1
    relief_duration_months: int = 0

@dataclass
class Grants:
    # LEO Feasibility (one-off)
    leo_feas_amount: float = 15000.0
    leo_feas_month: int = 1
    leo_as_income: bool = False     # NEW: if True, also shows in P&L ("Other income"); else cash-only
    # LEO Priming / Employment (monthly staffing relief)
    leo_prime_monthly: float = 0.0
    leo_prime_start: int = 1
    leo_prime_duration: int = 0
    # EI Innovation Voucher (one-off)
    ei_enabled: bool = True
    ei_amount: float = 5000.0
    ei_month: int = 2
    ei_route: str = "Reduce R&D"   # or "Other Income"
    # Capital allowances
    cap_allow_enabled: bool = True
    cap_allow_rate_pa: float = 0.125
    # R&D Credit
    rd_enabled: bool = True
    rd_spend_monthly: float = 2000.0
    rd_rate: float = 0.30
    rd_cash_month: int = 12
    # Sponsor prepay (cash)
    sponsor_prepay_cash: float = 0.0
    sponsor_prepay_month: int = 1

@dataclass
class Adaptive:
    enabled: bool = True
    plays_per_hour_threshold: float = 3.0
    min_window_hours: float = 2.0
    sponsor_share_threshold: float = 0.25
    rd_ramp_months: int = 6
    rd_ramp_value: float = 3000.0

# ----------------------------
# Presets
# ----------------------------
def preset(name: str):
    P = Partners()
    D = DAA()
    G = Grants()
    if name == "Baseline":
        P.pp_enabled = False
        P.pp_zero_fee_cap_month = 0.0
        P.pp_mdr_reduced = P.pp_mdr_base
        P.prize_sponsor_enabled = False
        P.capex_offset_amount = 8000.0
        P.consumables_cover_pct = 0.0
        P.av_spares_offset_pct = 0.0
        P.amb_hours_per_month = 0.0
        P.backup_connectivity_free = False
        D.daa_pct_ticket = 0.10
        D.exclude_sponsor_from_rent = True
        D.daa_sponsor_pct = 0.00
        D.daa_mag_monthly = 0.0
        G.rd_spend_monthly = 2000.0
        G.rd_rate = 0.30
    elif name == "Partner-Lite":
        P.pp_enabled = True
        P.pp_zero_fee_cap_month = 10000.0
        P.pp_mdr_reduced = 0.005
        P.prize_sponsor_enabled = True
        P.capex_offset_amount = 8000.0
        P.consumables_cover_pct = 0.0
        P.av_spares_offset_pct = 0.0
        P.amb_hours_per_month = 20.0
        P.backup_connectivity_free = True
        D.daa_pct_ticket = 0.10
        D.exclude_sponsor_from_rent = True
        D.daa_sponsor_pct = 0.00
        D.daa_mag_monthly = 0.0
        G.leo_feas_amount = 15000.0
        G.ei_enabled = True
        G.rd_spend_monthly = 2000.0
    else:  # Partner-Max
        P.pp_enabled = True
        P.pp_zero_fee_cap_month = 20000.0
        P.pp_mdr_reduced = 0.000
        P.prize_sponsor_enabled = True
        P.capex_offset_amount = 10000.0
        P.consumables_cover_pct = 1.0
        P.av_spares_offset_pct = 1.0
        P.amb_hours_per_month = 40.0
        P.backup_connectivity_free = True
        D.daa_pct_ticket = 0.08
        D.exclude_sponsor_from_rent = True
        D.daa_sponsor_pct = 0.00
        D.daa_mag_monthly = 0.0
        G.rd_spend_monthly = 3000.0
    return P, D, G

# ----------------------------
# Finance engine
# ----------------------------
def card_fees_monthly(gross_incl_vat: float, P: Partners) -> float:
    if not P.pp_enabled:
        return gross_incl_vat * nzf(P.pp_mdr_base)
    within = min(gross_incl_vat, nzf(P.pp_zero_fee_cap_month)) * nzf(P.pp_mdr_reduced)
    above  = max(0.0, gross_incl_vat - nzf(P.pp_zero_fee_cap_month)) * nzf(P.pp_mdr_base)
    return within + above

def project(core: Core, costs: Costs, P: Partners, D: DAA, G: Grants, A: Adaptive):
    months_idx, days = month_index(core.start_ym, core.months)
    plays_m = core.plays_per_day * days
    gross_ticket_incl_vat_m = plays_m * core.arpp_incl_vat
    ticket_ex_vat_m = gross_ticket_incl_vat_m / (1.0 + core.vat_rate)
    sponsor_rev_m = np.full(core.months, core.sponsorship_monthly, dtype=float)
    other_income_m = np.full(core.months, core.other_income_monthly, dtype=float)

    # ---------- Adaptive ----------
    shoulder_trim_weekly = nzf(P.shoulder_hours_reduced_per_week)
    if A.enabled:
        plays_per_hour = (core.plays_per_day / max(1.0, core.open_hours_per_day))
        if plays_per_hour < A.plays_per_hour_threshold:
            suggested = A.min_window_hours * 3.0  # Tue–Thu late windows
            shoulder_trim_weekly = max(shoulder_trim_weekly, suggested)
        est_total_rev = ticket_ex_vat_m.mean() + core.sponsorship_monthly + core.other_income_monthly
        sponsor_share = (core.sponsorship_monthly / max(1.0, est_total_rev))
        if sponsor_share > A.sponsor_share_threshold:
            D.exclude_sponsor_from_rent = True
            D.daa_sponsor_pct = 0.00
        rd_spend_series = np.full(core.months, G.rd_spend_monthly, dtype=float)
        ramp_n = int(min(core.months, max(0, int(A.rd_ramp_months))))
        if G.rd_enabled and ramp_n > 0:
            rd_spend_series[:ramp_n] = A.rd_ramp_value
    else:
        rd_spend_series = np.full(core.months, G.rd_spend_monthly if G.rd_enabled else 0.0, dtype=float)

    # ---------- EI voucher: P&L routing AND cash ----------
    ei_reduce_rnd = np.zeros(core.months)
    ei_other_income = np.zeros(core.months)
    ei_cash_m = np.zeros(core.months)
    if G.ei_enabled:
        m = max(1, int(G.ei_month)) - 1
        ei_cash_m[m] = G.ei_amount  # always cash in month m
        if G.ei_route == "Reduce R&D":
            ei_reduce_rnd[m] = min(G.ei_amount, rd_spend_series[m])
        else:
            ei_other_income[m] = G.ei_amount

    # ---------- LEO Feasibility: optional P&L + always cash ----------
    leo_other_income = np.zeros(core.months)
    leo_cash_m = np.zeros(core.months)
    if nzf(G.leo_feas_amount) > 0:
        m = max(1, int(G.leo_feas_month)) - 1
        leo_cash_m[m] = G.leo_feas_amount
        if getattr(G, "leo_as_income", False):
            leo_other_income[m] = G.leo_feas_amount

    # ---------- LEO Priming (staffing relief) ----------
    priming_relief_m = np.zeros(core.months)
    if nzf(G.leo_prime_monthly) > 0 and nzf(G.leo_prime_duration) > 0:
        start = max(1, int(G.leo_prime_start)) - 1
        end = min(core.months, start + int(G.leo_prime_duration))
        priming_relief_m[start:end] = G.leo_prime_monthly

    # ---------- Revenues (ex‑VAT) ----------
    other_income_total_m = other_income_m + leo_other_income + ei_other_income
    revenue_ex_vat_m = ticket_ex_vat_m + sponsor_rev_m + other_income_total_m

    # ---------- Direct/Operating costs ----------
    card_fees_m = np.array([card_fees_monthly(g, P) for g in gross_ticket_incl_vat_m], dtype=float)
    prize_prem_m = np.zeros(core.months) if P.prize_sponsor_enabled else plays_m * costs.prize_premium_per_play

    ticket_rent_m   = np.maximum(D.daa_mag_monthly, D.daa_pct_ticket * ticket_ex_vat_m)
    sponsor_rent_m  = (0.0 if D.exclude_sponsor_from_rent else D.daa_sponsor_pct * sponsor_rev_m)
    daa_rent_raw_m  = ticket_rent_m + sponsor_rent_m

    daa_relief_m = np.zeros(core.months)
    if nzf(D.relief_amount) > 0 and nzf(D.relief_duration_months) > 0:
        start = max(1, int(D.relief_start_month)) - 1
        end   = min(core.months, start + int(D.relief_duration_months))
        daa_relief_m[start:end] = D.relief_amount
    daa_rent_m = np.maximum(0.0, daa_rent_raw_m - daa_relief_m)

    amb_off_m = P.amb_hours_per_month * P.amb_rate
    shoulder_trim_cost_m = shoulder_trim_weekly * costs.avg_hourly_cost * WEEKS_PER_MONTH
    staffing_m = np.maximum(0.0, costs.staffing_monthly_base - amb_off_m - shoulder_trim_cost_m - priming_relief_m)

    consumables_m = costs.consumables_monthly_base * (1.0 - nzf(P.consumables_cover_pct))
    av_spares_m   = costs.av_spares_monthly_base * (1.0 - nzf(P.av_spares_offset_pct))
    connectivity_m = 0.0 if P.backup_connectivity_free else costs.connectivity_backup_5g
    pl_el_m        = costs.pl_el_insurance
    other_fixed_m  = costs.other_fixed_opex
    rnd_m          = np.maximum(0.0, rd_spend_series - ei_reduce_rnd)

    opex_components = (
        card_fees_m + prize_prem_m + daa_rent_m + staffing_m + consumables_m + av_spares_m
        + connectivity_m + pl_el_m + other_fixed_m + rnd_m
    )
    ebitda_m = revenue_ex_vat_m - opex_components

    # ---------- Depreciation ----------
    depr_m = np.zeros(core.months)
    if nzf(costs.capex_total) > 0 and nzf(costs.capex_depr_months) > 0:
        start  = max(1, int(costs.capex_month)) - 1
        months = int(costs.capex_depr_months)
        dep_base = max(0.0, costs.capex_total - (P.capex_offset_amount if int(P.capex_offset_month) == int(costs.capex_month) else 0.0))
        dep = dep_base / months if months > 0 else 0.0
        for i in range(start, min(core.months, start + months)):
            depr_m[i] = dep

    # ---------- Capital allowance & tax ----------
    cap_allow_m = np.zeros(core.months)
    if G.cap_allow_enabled and nzf(costs.capex_total) > 0:
        qual = max(0.0, costs.capex_total - (P.capex_offset_amount if int(P.capex_offset_month) == int(costs.capex_month) else 0.0))
        monthly_allow = qual * nzf(G.cap_allow_rate_pa) / 12.0
        start = max(1, int(costs.capex_month)) - 1
        for i in range(start, core.months):
            cap_allow_m[i] = monthly_allow

    ebit_m           = ebitda_m - depr_m
    taxable_profit_m = np.maximum(0.0, ebitda_m - cap_allow_m)
    corp_tax_m       = taxable_profit_m * core.corp_tax_rate
    rd_credit_m      = np.where(G.rd_enabled, rnd_m * nzf(G.rd_rate), 0.0)
    net_profit_m     = ebit_m - corp_tax_m + rd_credit_m

    # ---------- Cash view ----------
    capex_cash_m = np.zeros(core.months)
    if nzf(costs.capex_total) > 0:
        m = max(1, int(costs.capex_month)) - 1
        capex_cash_m[m] = max(0.0, costs.capex_total - (P.capex_offset_amount if int(P.capex_offset_month) == int(costs.capex_month) else 0.0))
    sponsor_prepay_cash_m = np.zeros(core.months)
    if nzf(G.sponsor_prepay_cash) > 0:
        m = max(1, int(G.sponsor_prepay_month)) - 1
        sponsor_prepay_cash_m[m] = G.sponsor_prepay_cash
    rd_credit_cash_m = np.zeros(core.months)
    if G.rd_enabled and nzf(G.rd_cash_month) > 0:
        m = max(1, int(G.rd_cash_month)) - 1
        rd_credit_cash_m[m] = rd_credit_m.sum()

    # NEW: grants cash included in net cash
    grants_cash_m = leo_cash_m + ei_cash_m
    operating_cash_proxy_m = ebitda_m - corp_tax_m + rd_credit_cash_m
    net_cash_m = operating_cash_proxy_m + sponsor_prepay_cash_m + grants_cash_m - capex_cash_m

    # ---------- Output tables ----------
    pnl_m = pd.DataFrame({
        "Month": months_idx.strftime("%Y-%m"),
        "Ticket ex-VAT": ticket_ex_vat_m,
        "Sponsorship": sponsor_rev_m,
        "Other income": other_income_total_m,
        "Card fees": -card_fees_m,
        "Prize premium": -prize_prem_m,
        "DAA rent": -daa_rent_m,
        "Staffing": -staffing_m,
        "Consumables": -consumables_m,
        "AV spares": -av_spares_m,
        "Connectivity": -connectivity_m,
        "PL/EL": -pl_el_m,
        "Other fixed": -other_fixed_m,
        "R&D expense": -rnd_m,
        "EBITDA": ebitda_m,
        "Depreciation": -depr_m,
        "EBIT": ebit_m,
        "Capital allowance": cap_allow_m,
        "Taxable profit": taxable_profit_m,
        "Corp tax": -corp_tax_m,
        "R&D credit": rd_credit_m,
        "Net profit": net_profit_m
    })

    cash_m = pd.DataFrame({
        "Month": months_idx.strftime("%Y-%m"),
        "Operating cash proxy": operating_cash_proxy_m,
        "Sponsor prepay (cash)": sponsor_prepay_cash_m,
        "Grants cash (LEO+EI)": grants_cash_m,
        "CAPEX cash": -capex_cash_m,
        "R&D credit cash": rd_credit_cash_m,
        "Net cash": net_cash_m,
        "LEO Feasibility (cash)": leo_cash_m,
        "EI Voucher (cash)": ei_cash_m
    })

    drivers = {
        "card_fees": card_fees_m, "prize_prem": prize_prem_m, "daa_rent": daa_rent_m,
        "staffing": staffing_m, "consumables": consumables_m, "av_spares": av_spares_m,
        "connectivity": np.full(core.months, connectivity_m), "pl_el": np.full(core.months, pl_el_m),
        "other_fixed": np.full(core.months, other_fixed_m), "rnd": rnd_m
    }
    return {"pnl": pnl_m, "cash": cash_m, "drivers": drivers}

# ----------------------------
# UI
# ----------------------------
st.title("19th Hole Challenge – Forensic Finance Dashboard")
st.caption("Multi‑month P&L and cash view with grants, partners, adaptive rules and scenario analysis. "
           "All P&L figures are ex‑VAT; card fees apply on gross ticket takings.")

tabs = st.tabs(["Overview", "Core & Timeline", "Grants & Tax", "Partners & Offsets", "DAA & Commercial",
                "Results", "Waterfall", "Sensitivity", "Explain / Export"])

# --- Core & timeline
with tabs[1]:
    st.subheader("Core drivers & timeline")
    colA, colB, colC = st.columns([1.2, 1, 1])
    scenario = colA.selectbox("Scenario preset", ["Baseline", "Partner-Lite", "Partner-Max"], index=0,
                              help="Prefill suggested defaults; you can still override any lever.")
    adaptive_on = colA.toggle("Adaptive Mode", value=True,
                              help="Auto-suggest shoulder trims, protect sponsor rent, ramp R&D early.")
    core = Core(
        start_ym=colB.text_input("Start (YYYY-MM)", "2026-03"),
        months=colC.number_input("Projection months", min_value=3, max_value=60, value=12, step=1),
        plays_per_day=st.number_input("Plays per day", 0.0, 10000.0, 150.0, 5.0),
        arpp_incl_vat=st.number_input("ARPP (incl VAT) €", 0.0, 100.0, 9.60, 0.10),
        sponsorship_monthly=st.number_input("Sponsorship (€/month)", 0.0, 1_000_000.0, 6000.0, 100.0),
        other_income_monthly=st.number_input("Other income (€/month)", 0.0, 1_000_000.0, 0.0, 100.0),
        open_hours_per_day=st.number_input("Open hours per day", 1.0, 24.0, 12.0, 1.0),
        vat_rate=st.number_input("VAT rate", 0.0, 1.0, VAT_DEFAULT, 0.01),
        corp_tax_rate=st.number_input("Corp tax rate", 0.0, 1.0, CORP_TAX_DEFAULT, 0.005)
    )
    st.markdown("**OPEX baseline (ex‑VAT)**")
    costs = Costs(
        staffing_monthly_base=st.number_input("Staffing base €/month", 0.0, 1_000_000.0, 13720.0, 100.0),
        avg_hourly_cost=st.number_input("Avg hourly cost €/hr", 0.0, 100.0, 14.5, 0.5),
        amb_rate=st.number_input("Ambassador rate €/hr", 0.0, 100.0, 16.0, 0.5),
        pl_el_insurance=st.number_input("PL/EL insurance €/month", 0.0, 1_000_000.0, 450.0, 50.0),
        consumables_monthly_base=st.number_input("Consumables €/month", 0.0, 1_000_000.0, 400.0, 50.0),
        av_spares_monthly_base=st.number_input("AV spares €/month", 0.0, 1_000_000.0, 300.0, 50.0),
        connectivity_backup_5g=st.number_input("Backup 5G €/month", 0.0, 1_000_000.0, 50.0, 10.0),
        other_fixed_opex=st.number_input("Other fixed OPEX €/month", 0.0, 1_000_000.0, 1500.0, 100.0),
        prize_premium_per_play=st.number_input("Prize premium €/attempt", 0.0, 10.0, 1.00, 0.10),
        capex_total=st.number_input("CAPEX total €", 0.0, 10_000_000.0, 32000.0, 500.0),
        capex_month=st.number_input("CAPEX month (1=go-live)", 1, 60, 1, 1),
        capex_depr_months=st.number_input("Depreciation months", 1, 120, 36, 1)
    )

# --- Grants & tax
with tabs[2]:
    st.subheader("Grants & Tax Levers")
    G = Grants()
    c1, c2, c3 = st.columns(3)
    G.leo_feas_amount = c1.slider("LEO Feasibility / Innovation (€)", 0, 50_000, 15000, 1000)
    G.leo_feas_month  = c1.number_input("LEO Feasibility – Month", 1, 60, 1, 1)
    G.leo_as_income   = c1.checkbox("LEO Feasibility to P&L (Other income)", value=False,
                                    help="If OFF, treat as cash-only (still included in Net Cash).")
    G.leo_prime_monthly = c2.slider("LEO Priming €/month", 0, 5000, 0, 100)
    G.leo_prime_start   = c2.number_input("Priming start month", 1, 60, 1, 1)
    G.leo_prime_duration= c2.number_input("Priming duration (months)", 0, 60, 0, 1)
    G.ei_enabled = c3.checkbox("EI Innovation Voucher active", True)
    G.ei_month   = c3.number_input("EI Voucher month", 1, 60, 2, 1)
    G.ei_route   = c3.selectbox("EI Voucher route", ["Reduce R&D", "Other Income"], index=0)
    G.cap_allow_enabled = st.checkbox("Capital allowances enabled", True)
    G.cap_allow_rate_pa = st.slider("Capital allowance annual rate", 0.0, 0.15, 0.125, 0.005)
    G.rd_enabled = st.checkbox("R&D credit enabled", True)
    G.rd_spend_monthly = st.slider("Qualifying R&D €/month", 0, 10_000, 2000, 500)
    G.rd_rate = st.slider("R&D credit rate", 0.0, 0.30, 0.30, 0.05)
    G.rd_cash_month = st.number_input("R&D credit cash month", 1, 60, 12, 1)
    st.markdown("---")
    G.sponsor_prepay_cash = st.number_input("Sponsor pre-pay (cash)", 0.0, 1_000_000.0, 0.0, 500.0)
    G.sponsor_prepay_month = st.number_input("Sponsor pre-pay – month", 1, 60, 1, 1)

# --- Partners & Offsets
with tabs[3]:
    st.subheader("Payments Partner (MDR reduction)")
    P, D_preset, G_preset = preset(scenario)
    P.pp_enabled = st.checkbox("Payments partner enabled", P.pp_enabled)
    P.pp_zero_fee_cap_month = st.slider("MDR cap €/month", 0, 50_000, int(P.pp_zero_fee_cap_month), 1000)
    P.pp_mdr_base = st.slider("Baseline MDR % (blended)", 0.0, 0.05, P.pp_mdr_base, 0.001)
    P.pp_mdr_reduced = st.slider("Reduced MDR % within cap", 0.0, 0.01, P.pp_mdr_reduced, 0.001)

    st.subheader("Prize Underwriting Sponsor")
    P.prize_sponsor_enabled = st.checkbox("Daily prize sponsored (sets prize premium to €0/attempt)",
                                          P.prize_sponsor_enabled)

    st.subheader("Equipment / Consumables / AV")
    c1, c2, _ = st.columns(3)
    P.capex_offset_amount = c1.slider("CAPEX offset (€)", 0, 20_000, int(P.capex_offset_amount), 500)
    P.capex_offset_month = c1.number_input("Offset month", 1, 60, int(P.capex_offset_month), 1)
    P.consumables_cover_pct = c2.slider("Consumables covered %", 0.0, 1.0, float(P.consumables_cover_pct), 0.05)
    P.av_spares_offset_pct = c2.slider("AV spares offset %", 0.0, 1.0, float(P.av_spares_offset_pct), 0.10)
    P.backup_connectivity_free = st.checkbox("Backup connectivity sponsored (→ €0)", P.backup_connectivity_free)

    st.subheader("Ambassador Hours Sponsored / Staffing Flex")
    P.amb_hours_per_month = st.slider("Sponsored ambassador hours / month", 0, 80, int(P.amb_hours_per_month), 5)
    P.amb_rate = st.slider("Ambassador rate €/hr", 12, 25, int(P.amb_rate), 1)
    P.shoulder_hours_reduced_per_week = st.slider("Manual shoulder hours reduced / week", 0.0, 40.0, 0.0, 1.0)

# --- DAA & Commercial
with tabs[4]:
    st.subheader("DAA commercial terms")
    D = D_preset
    D.daa_pct_ticket = st.slider("DAA % rent on ticket (ex‑VAT)", 0.0, 0.15, float(D.daa_pct_ticket), 0.005)
    D.exclude_sponsor_from_rent = st.checkbox("Exclude sponsor revenue from % rent", D.exclude_sponsor_from_rent)
    D.daa_sponsor_pct = st.slider("If included: % on sponsorship", 0.0, 0.05, float(D.daa_sponsor_pct), 0.01)
    D.daa_mag_monthly = st.slider("DAA MAG €/month", 0, 3000, int(D.daa_mag_monthly), 100)
    st.markdown("**Pilot relief (temporary OPEX reduction)**")
    D.relief_amount = st.slider("DAA relief €/month", 0, 3000, int(D.relief_amount), 100)
    D.relief_start_month = st.number_input("Relief start month", 1, 60, int(D.relief_start_month), 1)
    D.relief_duration_months = st.number_input("Relief duration (months)", 0, 60, int(D.relief_duration_months), 1)

# --- Adaptive
A = Adaptive(enabled=adaptive_on)

# --- Compute projections
res = project(core, costs, P, D, G, A)
pnl_m = res["pnl"]
cash_m = res["cash"]

# --- Overview
with tabs[0]:
    st.subheader("Key monthly KPIs")

    # Robust Month‑1 metrics: never depends on Period freq
    try:
        days_in_month_1 = pd.to_datetime(f"{core.start_ym}-01").days_in_month
    except Exception:
        days_in_month_1 = 30
    plays_month1 = int(core.plays_per_day * days_in_month_1)
    m1 = pnl_m.iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Plays / month (M1)", f"{plays_month1:,}",
              help="Estimated plays in month 1 (plays/day × days in month).")
    c2.metric("Ticket ex‑VAT (M1)", eur(m1["Ticket ex-VAT"]))
    c3.metric("EBIT (M1)", eur(m1["EBIT"]))
    c4.metric("Net profit (M1)", eur(m1["Net profit"]))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pnl_m["Month"], y=pnl_m["EBIT"], name="EBIT"))
    fig.add_trace(go.Scatter(x=pnl_m["Month"], y=pnl_m["Net profit"], name="Net profit"))
    fig.update_layout(title="EBIT & Net Profit by Month", xaxis_title="Month", yaxis_title="€ / month",
                      legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))
    st.plotly_chart(fig, use_container_width=True)

# --- Results
with tabs[5]:
    st.subheader("Monthly P&L (ex‑VAT)")
    st.dataframe(
        pnl_m.assign(**{
            "Ticket ex-VAT": pnl_m["Ticket ex-VAT"].map(eur),
            "Sponsorship": pnl_m["Sponsorship"].map(eur),
            "Other income": pnl_m["Other income"].map(eur),
            "Card fees": pnl_m["Card fees"].map(eur),
            "Prize premium": pnl_m["Prize premium"].map(eur),
            "DAA rent": pnl_m["DAA rent"].map(eur),
            "Staffing": pnl_m["Staffing"].map(eur),
            "Consumables": pnl_m["Consumables"].map(eur),
            "AV spares": pnl_m["AV spares"].map(eur),
            "Connectivity": pnl_m["Connectivity"].map(eur),
            "PL/EL": pnl_m["PL/EL"].map(eur),
            "Other fixed": pnl_m["Other fixed"].map(eur),
            "R&D expense": pnl_m["R&D expense"].map(eur),
            "EBITDA": pnl_m["EBITDA"].map(eur),
            "Depreciation": pnl_m["Depreciation"].map(eur),
            "EBIT": pnl_m["EBIT"].map(eur),
            "Capital allowance": pnl_m["Capital allowance"].map(eur),
            "Taxable profit": pnl_m["Taxable profit"].map(eur),
            "Corp tax": pnl_m["Corp tax"].map(eur),
            "R&D credit": pnl_m["R&D credit"].map(eur),
            "Net profit": pnl_m["Net profit"].map(eur)
        }),
        use_container_width=True
    )

    st.markdown("#### Cash view")
    st.dataframe(
        cash_m.assign(**{
            "Operating cash proxy": cash_m["Operating cash proxy"].map(eur),
            "Sponsor prepay (cash)": cash_m["Sponsor prepay (cash)"].map(eur),
            "Grants cash (LEO+EI)": cash_m["Grants cash (LEO+EI)"].map(eur),
            "CAPEX cash": cash_m["CAPEX cash"].map(eur),
            "R&D credit cash": cash_m["R&D credit cash"].map(eur),
            "Net cash": cash_m["Net cash"].map(eur),
            "LEO Feasibility (cash)": cash_m["LEO Feasibility (cash)"].map(eur),
            "EI Voucher (cash)": cash_m["EI Voucher (cash)"].map(eur)
        }),
        use_container_width=True
    )

# --- Waterfall (vs Baseline, M1)
with tabs[6]:
    st.subheader("Waterfall – Monthly EBIT lift by lever (vs Baseline)")
    P_base, D_base, G_base = preset("Baseline")
    res_base = project(core, costs, P_base, D_base, G_base, Adaptive(enabled=False))
    ebit_base = res_base["pnl"]["EBIT"].iloc[0]

    contribs = {}

    P_tmp = Partners(**asdict(P_base))
    P_tmp.pp_enabled = P.pp_enabled
    P_tmp.pp_zero_fee_cap_month = P.pp_zero_fee_cap_month
    P_tmp.pp_mdr_reduced = P.pp_mdr_reduced
    P_tmp.pp_mdr_base = P.pp_mdr_base
    e_pp = project(core, costs, P_tmp, D_base, G_base, Adaptive(enabled=False))["pnl"]["EBIT"].iloc[0] - ebit_base
    contribs["Payments partner (MDR)"] = e_pp

    P_tmp = Partners(**asdict(P_base)); P_tmp.prize_sponsor_enabled = P.prize_sponsor_enabled
    e_pr = project(core, costs, P_tmp, D_base, G_base, Adaptive(enabled=False))["pnl"]["EBIT"].iloc[0] - ebit_base
    contribs["Prize underwriting"] = e_pr

    P_tmp = Partners(**asdict(P_base))
    P_tmp.consumables_cover_pct = P.consumables_cover_pct
    P_tmp.av_spares_offset_pct = P.av_spares_offset_pct
    e_eq = project(core, costs, P_tmp, D_base, G_base, Adaptive(enabled=False))["pnl"]["EBIT"].iloc[0] - ebit_base
    contribs["Equipment & AV offsets"] = e_eq

    P_tmp = Partners(**asdict(P_base))
    P_tmp.amb_hours_per_month = P.amb_hours_per_month
    P_tmp.amb_rate = P.amb_rate
    P_tmp.shoulder_hours_reduced_per_week = P.shoulder_hours_reduced_per_week
    e_st = project(core, costs, P_tmp, D_base, G_base, Adaptive(enabled=False))["pnl"]["EBIT"].iloc[0] - ebit_base
    contribs["Staffing offsets"] = e_st

    D_tmp = DAA(**asdict(D_base))
    D_tmp.daa_pct_ticket = D.daa_pct_ticket
    D_tmp.exclude_sponsor_from_rent = D.exclude_sponsor_from_rent
    D_tmp.daa_sponsor_pct = D.daa_sponsor_pct
    e_daa = project(core, costs, P_base, D_tmp, G_base, Adaptive(enabled=False))["pnl"]["EBIT"].iloc[0] - ebit_base
    contribs["DAA terms"] = e_daa

    labels = ["Base EBIT"] + list(contribs.keys()) + ["Result"]
    vals = [ebit_base] + list(contribs.values()) + [0.0]
    measures = ["absolute"] + ["relative"] * len(contribs) + ["total"]
    figw = go.Figure(go.Waterfall(
        name="EBIT Lift", orientation="v", measure=measures, x=labels, y=vals,
        text=[eur(v) for v in vals], connector={"line": {"color": "#888"}}
    ))
    figw.update_layout(showlegend=False)
    st.plotly_chart(figw, use_container_width=True)

# --- Sensitivity
def sensitivity(core: Core, costs: Costs, P: Partners, D: DAA, G: Grants) -> pd.DataFrame:
    plays_opt = [50, 100, 150, 200]
    cap_opt   = [0.0, 10_000.0, 20_000.0]
    daa_opt   = [0.08, 0.10, 0.12]
    cons_opt  = [0.0, 0.5, 1.0]
    trim_opt  = [0.0, 6.0, 10.0]
    rows = []
    for ppd in plays_opt:
        for cap in cap_opt:
            for daa in daa_opt:
                for cons in cons_opt:
                    for trim in trim_opt:
                        c2 = Core(**asdict(core)); c2.plays_per_day = float(ppd)
                        p2 = Partners(**asdict(P)); p2.pp_zero_fee_cap_month = float(cap); p2.av_spares_offset_pct = float(cons); p2.shoulder_hours_reduced_per_week = float(trim)
                        d2 = DAA(**asdict(D)); d2.daa_pct_ticket = float(daa)
                        r = project(c2, costs, p2, d2, G, Adaptive(enabled=False))
                        rows.append({
                            "plays/day": ppd, "MDR cap": cap, "DAA %": daa, "AV/consum offset %": cons, "hrs trimmed/wk": trim,
                            "EBIT M1": r["pnl"]["EBIT"].iloc[0], "NetProfit M1": r["pnl"]["Net profit"].iloc[0]
                        })
    return pd.DataFrame(rows)

with tabs[7]:
    st.subheader("Sensitivity – Month‑1 snapshot")
    df = sensitivity(core, costs, P, D, G)
    st.dataframe(
        df.assign(**{"EBIT M1": df["EBIT M1"].map(eur), "NetProfit M1": df["NetProfit M1"].map(eur)}),
        use_container_width=True
    )

# --- Explain & Export
with tabs[8]:
    st.subheader("Explain (plain English)")
    st.markdown(
        "- **Card fees** apply on **gross** ticket+upsell takings. If a payments partner is ON, fees within the monthly cap use the **reduced MDR**; above the cap the **base MDR** applies.\n"
        "- **DAA rent** = max(**MAG**, % × **ticket ex‑VAT**) + (optional % on sponsorship if not excluded).\n"
        "- **Prize underwriting** sets the per‑attempt prize premium to **€0**.\n"
        "- **Consumables & AV**: cost × (1 − coverage/offset %).\n"
        "- **Staffing offsets**: sponsored ambassador hours and any shoulder‑hour trims reduce staffing OPEX.\n"
        "- **Capital allowances** create a monthly **tax shield**; **R&D credit** is shown below EBIT with cash received in your chosen month.\n"
        "- **Adaptive Mode** auto‑suggests shoulder trims when plays/hour are low, auto‑excludes sponsor revenue from rent when sponsor share is high, and ramps R&D for early months."
    )

    st.markdown("#### Export to Excel")
    def to_excel_bytes(assum: Dict, pnl: pd.DataFrame, cash: pd.DataFrame, sens: pd.DataFrame) -> bytes:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
            pd.DataFrame(list(assum.items()), columns=["Key", "Value"]).to_excel(w, sheet_name="Assumptions", index=False)
            pnl.to_excel(w, sheet_name="P&L_Monthly", index=False)
            cash.to_excel(w, sheet_name="Cashflow", index=False)
            sens.to_excel(w, sheet_name="Sensitivity_M1", index=False)
        return buf.getvalue()

    assumptions = {
        **{f"core_{k}": v for k, v in asdict(core).items()},
        **{f"cost_{k}": v for k, v in asdict(costs).items()},
        **{f"part_{k}": v for k, v in asdict(P).items()},
        **{f"daa_{k}": v for k, v in asdict(D).items()},
        **{f"grant_{k}": v for k, v in asdict(G).items()},
        **{f"adaptive_{k}": v for k, v in asdict(A).items()},
    }
    sens_m1 = sensitivity(core, costs, P, D, G)
    excel_bytes = to_excel_bytes(assumptions, pnl_m, cash_m, sens_m1)
    st.download_button("Download workbook", data=excel_bytes,
                       file_name="19HC_Forensic_Dashboard.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
