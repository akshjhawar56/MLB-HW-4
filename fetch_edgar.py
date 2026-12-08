"""fetch_edgar.py: download dated company documents from SEC EDGAR (run once, online; not needed by make_vectors.py).

For every stock it picks filings that were public before the relevant decision date:
  * established stocks: the latest annual report (10-K / 20-F / 40-F) filed on or before
      - 2026-03-02 (the final cutoff)                          -> role "final"
      - 2025-07-01 (decision date of the historical tests)     -> role "bt"
  * IPOs (2025H2 and 2026): the latest full registration statement (S-1, F-1, S-11, Form 10, ...
    or an amendment) filed strictly before the listing date      -> role "final" (also used by the tests)
The industry code is read from that filing's own SEC header (ASSIGNED-SIC), so it is dated.
Raw files are cached in cache/ (not part of the submission). Output: cache/edgar_index.csv

SEC asks automated clients to send a User-Agent with a contact name and email and to stay below
10 requests per second. Set it before running, e.g. in PowerShell:
    $env:SEC_USER_AGENT = "Your Name your@email"; python fetch_edgar.py
"""
import json
import os
import re
import sys
import time

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
FINAL_CUTOFF = "2026-03-02"
BT_CUTOFF = "2025-07-01"
ANNUAL = {"10-K", "20-F", "40-F", "10-K405", "10-KT"}
REGISTRATION = {"S-1", "S-1/A", "F-1", "F-1/A", "S-11", "S-11/A", "10-12B", "10-12B/A", "20FR12B",
                "20FR12B/A", "1-A", "1-A/A", "F-4", "F-4/A", "S-4", "S-4/A", "10-12G", "10-12G/A"}
PROSPECTUS = {"424B4", "424B1", "424B3"}
UA = None
_last = [0.0]


def get(url):
    for attempt in range(6):
        wait = 0.15 - (time.time() - _last[0])  # at most ~7 requests per second
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            r = requests.get(url, headers=UA, timeout=90)
        except requests.RequestException:
            time.sleep(2 + 3 * attempt)
            continue
        if r.status_code == 200:
            return r.content
        if r.status_code in (403, 429, 500, 502, 503):
            time.sleep(2 + 3 * attempt)
            continue
        return None
    return None


def cached(path, url):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", errors="replace")
    raw = get(url)
    if raw is None:
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(raw)
    return raw.decode("utf-8", errors="replace")


def filings_table(cik):
    """All filings of a company (recent block plus the older pages)."""
    js = json.loads(cached(os.path.join(CACHE, "submissions", f"{int(cik)}.json"),
                           f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json"))
    frames = [pd.DataFrame(js["filings"]["recent"])]
    for extra in js["filings"].get("files", []):
        name = extra["name"]
        sub = cached(os.path.join(CACHE, "submissions", name), f"https://data.sec.gov/submissions/{name}")
        if sub:
            frames.append(pd.DataFrame(json.loads(sub)))
    df = pd.concat(frames, ignore_index=True)
    meta = {"sic_current": js.get("sic", ""), "sic_desc_current": js.get("sicDescription", ""),
            "state_inc_current": js.get("stateOfIncorporation", ""), "category": js.get("category", "")}
    return df, meta


def candidates(df, forms, before, strict, ipo):
    """Eligible filings, newest first."""
    d = df[df["form"].isin(forms)]
    d = d[d["filingDate"] < before] if strict else d[d["filingDate"] <= before]
    if ipo:
        if d.empty:  # fall back to a final prospectus filed before the listing date
            d = df[df["form"].isin(PROSPECTUS) & (df["filingDate"] < before)]
        if d.empty:
            return d
        # skip exhibit-only amendments: keep filings at least 30% as large as the biggest one
        d = d[d["size"] >= 0.3 * d["size"].max()]
    return d.sort_values(["filingDate", "size"], ascending=[False, False])


def pick(df, forms, before, strict, ipo):
    d = candidates(df, forms, before, strict, ipo)
    return None if d.empty else d.iloc[0]


def header_info(cik, acc):
    nod = acc.replace("-", "")
    base = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{nod}/"
    txt = None
    for suffix in (f"{acc}.hdr.sgml", f"{acc}-index-headers.html", f"{acc}-index.htm"):
        txt = cached(os.path.join(CACHE, "hdr", f"{acc}__{suffix.split('.')[-1]}.txt"), base + suffix)
        if txt and ("SIC" in txt.upper()):
            break
    if not txt:
        return {}
    out = {}
    m = (re.search(r"<ASSIGNED-SIC>\s*(\d{3,4})", txt)
         or re.search(r"STANDARD INDUSTRIAL CLASSIFICATION:[^\[\n]*\[(\d{3,4})\]", txt)
         or re.search(r"SIC</acronym>:\s*(?:<[^>]+>\s*)*(\d{3,4})", txt)
         or re.search(r"[?&]SIC=(\d{3,4})", txt))
    if m:
        out["sic_filing"] = m.group(1)
    m = re.search(r"<STATE-OF-INCORPORATION>\s*(\w+)", txt) or re.search(r"STATE OF INCORPORATION:\s*(\w+)", txt)
    if m:
        out["state_inc_filing"] = m.group(1)
    m = re.search(r"<BUSINESS-ADDRESS>.*?<STATE>\s*(\w+)", txt, re.S) or re.search(r"BUSINESS ADDRESS:.*?STATE:\s*(\w+)", txt, re.S)
    if m:
        out["biz_state_filing"] = m.group(1)
    return out


def main():
    global UA
    agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if "@" not in agent:
        agent = input("SEC requires a contact in the User-Agent. Type 'Your Name your@email' and press Enter: ").strip()
    if "@" not in agent:
        sys.exit("No contact given: set SEC_USER_AGENT to 'Your Name your@email' and run again.")
    UA = {"User-Agent": agent, "Accept-Encoding": "gzip, deflate"}
    comp = pd.read_csv(os.path.join(HERE, "data", "companies.csv"), dtype=str)
    rows = []
    for _, c in comp.iterrows():
        try:
            df, meta = filings_table(c.sec_cik)
        except Exception as e:  # network or parse failure: report and continue
            print("FAIL submissions", c.stock_id, c.company_name, repr(e), flush=True)
            continue
        if c.status == "established":
            jobs = [("final", ANNUAL, FINAL_CUTOFF, False, False), ("bt", ANNUAL, BT_CUTOFF, False, False)]
        else:
            jobs = [("final", REGISTRATION, c.listing_date, True, True)]
        for role, forms, before, strict, ipo in jobs:
            cands = candidates(df, forms, before, strict, ipo)
            if cands.empty:
                print("NO FILING", c.stock_id, c.company_name, role, flush=True)
                continue
            # newest eligible filing whose main document is a full document (an amendment can be a stub)
            for _, f in cands.head(6).iterrows():
                acc, doc = f["accessionNumber"], f["primaryDocument"]
                url = f"https://www.sec.gov/Archives/edgar/data/{int(c.sec_cik)}/{acc.replace('-', '')}/{doc}"
                ext = os.path.splitext(doc)[1].lower() or ".htm"
                path = os.path.join("cache", "docs", f"{acc}{ext}")
                html = cached(os.path.join(HERE, path), url)
                if html and len(html) > 300_000:
                    break
                # EDGAR sometimes lists the filing-fee exhibit as the primary document: take the largest
                # non-exhibit HTML document of the same filing instead
                base = f"https://www.sec.gov/Archives/edgar/data/{int(c.sec_cik)}/{acc.replace('-', '')}/"
                idx = cached(os.path.join(CACHE, "index", f"{acc}.json"), base + "index.json")
                if idx:
                    items = json.loads(idx)["directory"]["item"]
                    docs = [it for it in items if it["name"].lower().endswith((".htm", ".html"))
                            and not re.search(r"ex[-_]?\d|exfiling|filingfee|index", it["name"].lower())]
                    docs = sorted(docs, key=lambda it: -int(it.get("size") or 0))
                    if docs and int(docs[0].get("size") or 0) > 300_000:
                        doc = docs[0]["name"]
                        url = base + doc
                        ext = os.path.splitext(doc)[1].lower() or ".htm"
                        path = os.path.join("cache", "docs", f"{acc}_{doc}")
                        html = cached(os.path.join(HERE, path), url)
                        if html and len(html) > 300_000:
                            break
            info = header_info(c.sec_cik, acc)
            rows.append({"stock_id": c.stock_id, "role": role, "form": f["form"], "filing_date": f["filingDate"],
                         "accession": acc, "url": url, "doc_path": path, "doc_ok": html is not None,
                         "doc_bytes": len(html) if html else 0, **meta, **info})
            print(c.stock_id, role, f["form"], f["filingDate"], "SIC", info.get("sic_filing", "?"),
                  f"{(len(html) if html else 0) // 1000} kB", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(CACHE, "edgar_index.csv"), index=False)
    print("DONE", len(out), "documents;", int(out.doc_ok.sum()), "downloaded;",
          int(out.get("sic_filing", pd.Series(dtype=str)).notna().sum()), "with dated SIC", flush=True)


if __name__ == "__main__":
    main()
