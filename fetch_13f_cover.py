"""fetch_13f_cover.py: dated whole-portfolio totals of the 200 investors from their 13F cover pages.

For every investor and every 13F-HR (or 13F-HR/A restatement) filed for the 2025 quarter-ends, it
reads the cover page (primary_doc.xml): the number of entries in the information table and their total
value. These are the same totals as manager_info.csv gives for December 2025, but for every quarter, so
the historical tests can use the totals that were public at their decision dates.
Output: cache/cover_13f.csv (manager_id, quarter_end, filing_date, form, amendment_type, entries, value, url).
With --offline it rebuilds the table from the cached cover pages and makes no requests.
Waits until fetch_edgar.py has finished so the two never run at once (SEC limit: 10 requests/second).
    $env:SEC_USER_AGENT = "Your Name your@email"; python fetch_13f_cover.py
"""
import json
import os
import re
import sys
import time

import pandas as pd

import fetch_edgar as fe

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
QE = {"03-31", "06-30", "09-30", "12-31"}


def main():
    agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if "@" not in agent and "--offline" not in sys.argv:
        agent = input("SEC requires a contact in the User-Agent. Type 'Your Name your@email' and press Enter: ").strip()
    if "@" in agent:
        fe.UA = {"User-Agent": agent, "Accept-Encoding": "gzip, deflate"}
    else:  # --offline: rebuild the table from files already cached, make no requests
        fe.get = lambda url: None
    while not os.path.exists(os.path.join(CACHE, "edgar_index.csv")):
        print("waiting for fetch_edgar.py to finish ...", flush=True)
        time.sleep(30)
    mi = pd.read_csv(os.path.join(HERE, "data", "manager_info.csv"), dtype=str)
    rows = []
    for _, m in mi.iterrows():
        try:  # the "recent" block of the submissions file covers at least the last year of filings
            js = json.loads(fe.cached(os.path.join(CACHE, "submissions", f"{int(m.sec_cik)}.json"),
                                      f"https://data.sec.gov/submissions/CIK{int(m.sec_cik):010d}.json"))
            df = pd.DataFrame(js["filings"]["recent"])
        except Exception as e:
            print("FAIL", m.manager_id, repr(e), flush=True)
            continue
        rd = df["reportDate"].astype(str)
        d = df[df["form"].isin(["13F-HR", "13F-HR/A"]) & (rd >= "2024-12-31") & (rd <= "2025-12-31")
               & (df["filingDate"].astype(str) <= "2026-03-02")]
        for _, f in d.iterrows():
            acc, doc = f["accessionNumber"], f["primaryDocument"]
            base = f"https://www.sec.gov/Archives/edgar/data/{int(m.sec_cik)}/{acc.replace('-', '')}/"
            # primaryDocument can point at the XSL-rendered copy; the raw XML sits at the folder root
            name = os.path.basename(doc)
            txt = fe.cached(os.path.join(CACHE, "cover", f"{acc}.xml"), base + name)
            if not txt or "tableEntryTotal" not in txt:
                continue
            g = lambda tag: (re.search(rf"<(?:\w+:)?{tag}>\s*([^<]*)<", txt) or [None, ""])[1].strip()
            rows.append({"manager_id": m.manager_id, "quarter_end": f["reportDate"], "filing_date": f["filingDate"],
                         "form": f["form"], "amendment_type": g("amendmentType"), "entries": g("tableEntryTotal"),
                         "value": g("tableValueTotal"), "url": base + name})
        print(m.manager_id, len(d), "filings", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(CACHE, "cover_13f.csv"), index=False)
    print("DONE", len(out), "cover pages", flush=True)


if __name__ == "__main__":
    main()
