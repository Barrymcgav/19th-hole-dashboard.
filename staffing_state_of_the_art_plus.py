# -*- coding: utf-8 -*-
"""
19HC – Staffing (T1) with AviationEdge Live Departures

What this does:
---------------
1) Fetches Dublin departures (AviationEdge API) or accepts CSV/XLSX upload.
2) Converts flights -> hourly SECURITY arrivals:
   - Short-haul: 120–45 mins before STD
   - Long-haul: 180–60 mins before STD
3) Converts to kiosk passers -> players -> attempts via funnel.
4) Staffs per hour with QED (square-root safety staffing).
5) Builds a monthly roster (greedy or CP-SAT if OR-Tools installed).
6) (Optional) DES validation for a chosen day (SimPy).
7) Exports to Excel.

Run:
  python -m streamlit run staffing_state_of_the_art_live.py
"""

import json, math, calendar
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Optional libs
try:
    import simpy
except Exception:
    simpy = None

try:
    from ortools.sat.python import cp_model
except Exception:
    cp_model = None

try:
    from sklearn.linear_model import Ridge
    SK_OK = True
except Exception:
    SK_OK = False

import requests

# ------------------ CONFIG ------------------
st.set_page_config(page_title="19HC – Staffing (T1, Live Departures)", layout="wide")

# Put your AviationEdge API key here
AVIATIONEDGE_API_KEY = "9a09f9-f67ea7"

DEFAULT_SEATMAP = {"A320":186,"B737-800":189,"A330-300":300,"B787":300,"A350":300}

WINDOWS = {
    "short": (120,45),
    "long": (180,60),
}

# ------------------ Helpers ------------------

def guess_class(ac: str) -> str:
    s = (ac or "").upper()
    return "long" if any(k in s for k in ["A330","A350","B787","B777","A380"]) else "short"

def seat_lookup(ac: str, custom: dict) -> int:
    s = (ac or "").upper().replace(" ","")
    for k,v in custom.items():
        if k.upper().replace(" ","") in s: return int(v)
    for k,v in DEFAULT_SEATMAP.items():
        if k.upper().replace(" ","") in s: return int(v)
    return 180

# ------------------ Departures ingest ------------------

@st.cache_data(ttl=600)
def fetch_live_departures(date_str: str) -> pd.DataFrame:
    """
    Fetch DUB departures from AviationEdge Schedules API.
    """
    url = "https://aviation-edge.com/v2/public/timetable"
    params = {
        "key": AVIATIONEDGE_API_KEY,
        "iataCode": "DUB",
        "type": "departure",
        "date": date_str
    }
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        st.error(f"Error fetching departures: {e}")
        return pd.DataFrame()

    rows=[]
    for f in data:
        try:
            std = pd.to_datetime(f["departure"]["scheduledTime"], errors="coerce")
            ac = f.get("aircraft",{}).get("icaoCode","")
            rows.append({
                "std_dt": std,
                "aircraft": ac,
                "flight_no": f.get("flight",{}).get("iataNumber",""),
                "airline": f.get("airline",{}).get("name",""),
                "date": std.date() if pd.notna(std) else date_str
            })
        except Exception:
            continue
    return pd.DataFrame(rows).dropna(subset=["std_dt"])

def parse_departures(upload) -> pd.DataFrame:
    if upload is None: return pd.DataFrame()
    try:
        df = pd.read_csv(upload)
    except Exception:
        try: df = pd.read_excel(upload)
        except Exception: return pd.DataFrame()
    cols = {c.lower(): c for c in df.columns}
    date_col = next((cols[k] for k in cols if k in ["date","flight_date","dep_date"]),None)
    time_col = next((cols[k] for k in cols if k in ["time","std","scheduled","dep_time"]),None)
    ac_col   = next((cols[k] for k in cols if k in ["aircraft","ac_type","aircraft_type"]),None)
    if not date_col or not time_col: return pd.DataFrame()
    dt_series = pd.to_datetime(df[date_col].astype(str)+" "+df[time_col].astype(str), errors="coerce")
    return pd.DataFrame({"std_dt":dt_series,"aircraft":df[ac_col] if ac_col else ""}).dropna(subset=["std_dt"])

# ------------------ Flight → Security hours ------------------

def spread_security_hours(std: pd.Timestamp, pax: float, ac_class: str) -> dict:
    hi,lo = WINDOWS["long" if ac_class=="long" else "short"]
    mins = list(range(lo,hi,5))
    per = pax/max(1,len(mins))
    out={}
    for m in mins:
        t = std - pd.Timedelta(minutes=m)
        hour = pd.Timestamp(year=t.year,month=t.month,day=t.day,hour=t.hour)
        out[hour]=out.get(hour,0.0)+per
    return out

def flights_to_security_hourly(df_dep: pd.DataFrame, seat_map: dict, lf_short: float, lf_long: float) -> pd.DataFrame:
    if df_dep.empty: return pd.DataFrame(columns=["hour_ts","pax_security"])
    rows=[]
    for _,r in df_dep.iterrows():
        ac_class = guess_class(str(r.get("aircraft","")))
        seats = seat_lookup(str(r.get("aircraft","")), seat_map)
        lf = lf_long if ac_class=="long" else lf_short
        pax = seats*lf
        alloc=spread_security_hours(r["std_dt"],pax,ac_class)
        for h,val in alloc.items():
            rows.append({"hour_ts":h,"pax":val})
    if not rows: return pd.DataFrame(columns=["hour_ts","pax_security"])
    return pd.DataFrame(rows).groupby("hour_ts",as_index=False).sum().rename(columns={"pax":"pax_security"})

# ------------------ Calibration ------------------

def ridge_calibrate_hod(sec_hourly: pd.DataFrame, observed: pd.DataFrame, alpha=2.0):
    if sec_hourly.empty: return pd.DataFrame({"hour":list(range(24)),"adj":[0.0]*24}),1.0
    hod=sec_hourly.copy(); hod["hour"]=hod["hour_ts"].dt.hour
    hod=hod.groupby("hour",as_index=False)["pax_security"].sum()
    if observed is None or observed.empty: return hod.rename(columns={"pax_security":"adj"}),1.0
    obs=observed.copy()
    if "hour" not in obs or "passers" not in obs: return hod.rename(columns={"pax_security":"adj"}),1.0
    if SK_OK:
        try:
            X=[];y=[]
            for _,r in obs.iterrows():
                vec=np.zeros(24); vec[int(r["hour"])]=1; X.append(vec); y.append(float(r["passers"]))
            model=Ridge(alpha=alpha,fit_intercept=False).fit(np.array(X),np.array(y))
            mult=np.maximum(0.2,model.coef_)
            hod["adj"]=hod["pax_security"]*hod["hour"].map({h:mult[h] for h in range(24)})
            return hod[["hour","adj"]],1.0
        except: pass
    return hod.rename(columns={"pax_security":"adj"}),1.0

# ------------------ Funnel & Staffing ------------------

def hod_to_kiosk_attempts(hod: pd.DataFrame, pen, notice, stop, convert, attempts, retries):
    df=hod.copy()
    df["kiosk_passers"]=df["adj"]*pen
    df["unique_players"]=df["kiosk_passers"]*notice*stop*convert
    df["plays"]=df["unique_players"]*attempts*(1.0+retries)
    return df[["hour","kiosk_passers","unique_players","plays"]]

def qed_staff(plays: np.ndarray, service_sec: float, beta: float):
    mu=3600.0/max(1.0,service_sec)
    lam=np.maximum(0.0,plays)
    R=lam/mu
    s=np.where(R>0,np.ceil(R+beta*np.sqrt(R)),0).astype(int)
    def wait(lmbd,mu,c):
        if c<=0:return 0.0
        rho=lmbd/(c*mu)
        if rho>=1.0:return 60.0
        a=lmbd/mu
        summ=sum((a**k)/math.factorial(k) for k in range(c))
        p0=1.0/(summ+(a**c)/(math.factorial(c)*(1-a/c)))
        pc=(a**c*p0)/(math.factorial(c)*(1-a/c))
        wq=pc/(c*mu-lmbd)
        return max(0.0,wq*60.0)
    wq=np.array([wait(lam[i],mu,int(s[i])) for i in range(len(s))])
    return s,wq

# ------------------ UI ------------------

st.title("19HC – Staffing (T1, Live Departures)")

with st.sidebar:
    st.header("Departures")
    use_live=st.checkbox("Use LIVE Dublin departures",value=False)
    target_date=st.date_input("Date",value=pd.Timestamp.today().date())
    dep_file=None
    if not use_live:
        dep_file=st.file_uploader("Departures CSV/XLSX",type=["csv","xlsx"])
    seat_json=st.text_area("Seat map JSON",value=json.dumps(DEFAULT_SEATMAP,indent=2))
    try: seat_map={k:int(v) for k,v in json.loads(seat_json).items()}
    except: seat_map=DEFAULT_SEATMAP
    lf_short=st.slider("Load factor short-haul",0.5,1.0,0.90,0.01)
    lf_long=st.slider("Load factor long-haul",0.5,1.0,0.88,0.01)
    st.subheader("Funnel")
    pen=st.slider("Penetration",0.0,1.0,0.5,0.05)
    notice=st.slider("Notice %",0.0,1.0,0.2,0.01)
    stop=st.slider("Stop %",0.0,1.0,0.08,0.005)
    convert=st.slider("Convert %",0.0,1.0,0.4,0.01)
    attempts=st.slider("Attempts/player",0.5,5.0,1.5,0.05)
    retries=st.slider("Retry share",0.0,1.0,0.8,0.05)
    st.subheader("Staffing")
    service_sec=st.number_input("Service time (sec)",30,300,90,5)
    beta_qed=st.slider("QED β",0.0,3.0,1.0,0.1)

# Load departures
if use_live:
    df_dep=fetch_live_departures(pd.to_datetime(target_date).strftime("%Y-%m-%d"))
else:
    df_dep=parse_departures(dep_file) if dep_file else pd.DataFrame()

if df_dep.empty:
    st.warning("No departures found.")
    st.stop()

st.success(f"Loaded {len(df_dep)} departures.")

sec_hourly=flights_to_security_hourly(df_dep,seat_map,lf_short,lf_long)
hod,scale=ridge_calibrate_hod(sec_hourly,pd.DataFrame(),alpha=2.0)

plays=hod_to_kiosk_attempts(hod,pen,notice,stop,convert,attempts,retries)
st.subheader("Kiosk funnel (hourly)")
st.dataframe(plays,width="stretch")
fig=go.Figure()
fig.add_trace(go.Bar(x=plays["hour"],y=plays["plays"],name="Attempts"))
st.plotly_chart(fig,config={"responsive":True})

staff_vec,wq_vec=qed_staff(plays["plays"].values,service_sec,beta_qed)
st.subheader("QED Staffing")
st.dataframe(pd.DataFrame({"hour":plays["hour"],"plays":plays["plays"],"staff":staff_vec,"wait":wq_vec}),
             width="stretch")
st.plotly_chart(px.bar(x=plays["hour"],y=staff_vec,title="Operators Required"),config={"responsive":True})
