import os
import time
import requests
import pandas as pd

GDELT_QUERIES = {
    "IBM": 'IBM quantum',
    "GOOGLE": 'Google quantum',
    "MICROSOFT TECH LICENSING": 'Microsoft quantum',
    "INTEL": 'Intel quantum',
    "NEC": 'NEC quantum',
    "FUJITSU": 'Fujitsu quantum',
    "ORIGIN QUANTUM COMPUTING TECH HEFEI": '"Origin Quantum"',
    "RIGETTI": 'Rigetti',
    "D WAVE SYSTEMS": '"D-Wave" quantum',
    "IONQ": 'IonQ',
    "1QB INFORMATION TECH": '1QBit',
    "QUANTINUUM": 'Quantinuum',
    "IQM FINLAND": 'IQM quantum',
    "PSIQUANTUM": 'PsiQuantum',
    "ATOM COMPUTING": '"Atom Computing"',
    "QUANTUM MACHINES": '"Quantum Machines" quantum',
}

BASE_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
START_DT = "20210101000000"
END_DT = "20261205235959"
OUT_CSV = "gdelt_16_firms_summary.csv"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json,text/plain,*/*",
}

def fetch_timeline(query: str, mode: str) -> tuple[pd.DataFrame, str]:
    params = {
        "query": query,
        "mode": mode,
        "startdatetime": START_DT,
        "enddatetime": END_DT,
        "format": "json",
    }
    for attempt in range(3):
        try:
            resp = requests.get(BASE_URL, params=params, headers=HEADERS, timeout=45)
            if resp.status_code == 429 or "Please limit requests" in resp.text:
                wait = 15 * (attempt + 1)
                print(f"    -> 429 throttle, waiting {wait}s...", flush=True)
                time.sleep(wait)
                continue
            if resp.ok and "application/json" in resp.headers.get("Content-Type", ""):
                tl = resp.json().get("timeline", [])
                if tl and tl[0].get("data"):
                    df = pd.DataFrame(tl[0]["data"])
                    df["year"] = df["date"].str[:4].astype(int)
                    return df[["year", "date", "value"]], "ok"
                return pd.DataFrame(columns=["year", "date", "value"]), "no_data"
            msg = resp.text.strip().splitlines()[0][:70] if resp.text else f"HTTP {resp.status_code}"
            print(f"    -> Error: {msg}", flush=True)
            time.sleep(10)
        except requests.RequestException as exc:
            print(f"    -> Timeout/Network ({type(exc).__name__}), waiting 15s...", flush=True)
            time.sleep(15)
    return pd.DataFrame(columns=["year", "date", "value"]), "rate_limited"

# Load cached rows (keeps IBM=14692 if already saved!)
existing = pd.read_csv(OUT_CSV).set_index("firm").to_dict(orient="index") if os.path.exists(OUT_CSV) else {}
rows_by_firm = {}

for firm in GDELT_QUERIES:
    if firm in existing and existing[firm].get("vol_status") in ("ok", "no_data"):
        rows_by_firm[firm] = existing[firm]
    else:
        rows_by_firm[firm] = {
            "firm": firm,
            "vol_status": "pending",
            "tone_status": "pending",
            "gdelt_vol_2021_2022": 0.0,
            "gdelt_vol_2023_2026": 0.0,
            "gdelt_vol_total": 0.0,
            "gdelt_momentum_ratio": 1.0,
            "gdelt_tone_2023_2026": None,
        }

def save():
    pd.DataFrame([rows_by_firm[f] for f in GDELT_QUERIES]).to_csv(OUT_CSV, index=False)

print("=== PASS 1: Volume (16 firms, 1 lightweight call per firm) ===", flush=True)
for idx, (firm, query) in enumerate(GDELT_QUERIES.items(), start=1):
    row = rows_by_firm[firm]
    if row["vol_status"] in ("ok", "no_data"):
        print(f"[{idx:02d}/16] {firm}: cached (vol={row['gdelt_vol_total']:.0f})", flush=True)
        continue

    print(f"[{idx:02d}/16] {firm} ({query})...", end=" ", flush=True)
    df_v, st = fetch_timeline(query, "TimelineVolRaw")
    row["vol_status"] = st
    if not df_v.empty:
        v21 = float(df_v[df_v["year"].between(2021, 2022)]["value"].sum())
        v23 = float(df_v[df_v["year"].between(2023, 2026)]["value"].sum())
        row["gdelt_vol_2021_2022"] = v21
        row["gdelt_vol_2023_2026"] = v23
        row["gdelt_vol_total"] = v21 + v23
        row["gdelt_momentum_ratio"] = (v23 + 1.0) / (v21 + 1.0)
    save()
    print(f"vol={row['gdelt_vol_total']:.0f} ({st})", flush=True)
    time.sleep(8.0)  # Strict 8s pause AFTER response completes

print("\n=== PASS 2: Average Tone (2021-2026) ===", flush=True)
for idx, (firm, query) in enumerate(GDELT_QUERIES.items(), start=1):
    row = rows_by_firm[firm]
    if row["tone_status"] in ("ok", "no_data") or row["vol_status"] != "ok":
        continue
    print(f"[{idx:02d}/16] {firm} tone...", end=" ", flush=True)
    df_t, st = fetch_timeline(query, "TimelineTone")
    row["tone_status"] = st
    if not df_t.empty:
        row["gdelt_tone_2023_2026"] = float(df_t[df_t["year"].between(2023, 2026)]["value"].mean())
    save()
    print(f"tone={row['gdelt_tone_2023_2026']} ({st})", flush=True)
    time.sleep(8.0)

print("\nComplete! Saved to", OUT_CSV)