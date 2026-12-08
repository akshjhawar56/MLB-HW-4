"""build_external.py: assemble external.parquet, the one extra data file (everything brought in from outside).

One table, one row per item:
  kind = "filing":   one EDGAR filing per stock and role ("final": latest annual report filed by 2026-03-02,
                     or an IPO's last registration statement before it listed; "bt": latest annual report
                     filed by 2025-07-01, used only by the historical tests). Columns: stock_id, role, form,
                     filing_date (publication date), url (source), sic (from the filing's own SEC header),
                     section (heading the text starts at), n_words, text (business description, company name
                     replaced by "the Company"), and <model>_<j>: the text embedding from each approved model.
  kind = "cover13f": the cover page of each investor's 13F-HR filed for a 2025 quarter-end
                     (manager_id, quarter_end, filing_date, entries = positions, value = US$ total, url).
"""
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
MODELS = ["bge", "mpnet", "gte", "e5"]
# extract_text.py records the heading pattern it matched; store a readable name instead
SECTION_NAMES = [(r"items\?\\s\*1", "Item 1. Business"), (r"item\\s\*4", "Item 4. Information on the Company"),
                 (r"prospectus\\s\+summary", "Prospectus Summary"), (r"our\\s\+company", "Our Company"),
                 (r"business\\s\*\\n", "Business"), (r"summary", "Summary"), (r"overview", "Overview"),
                 (r"fallback", "no heading found: text after the cover and contents")]


def section_name(pattern):
    for key, name in SECTION_NAMES:
        if re.search(key, pattern):
            return name
    raise ValueError(f"unknown section pattern {pattern!r}")


def main():
    docs = pd.read_parquet(os.path.join(CACHE, "texts.parquet"))
    docs["section"] = docs["section"].map(section_name)
    parts = [docs.assign(kind="filing")]
    for m in MODELS:
        path = os.path.join(CACHE, f"emb_{m}.npy")
        if os.path.exists(path):
            E = np.load(path).astype(np.float32)
            parts[0] = pd.concat([parts[0], pd.DataFrame(E, columns=[f"{m}_{j}" for j in range(E.shape[1])])], axis=1)
    cov = os.path.join(CACHE, "cover_13f.csv")
    if os.path.exists(cov):
        c = pd.read_csv(cov, dtype={"manager_id": str, "quarter_end": str, "filing_date": str})
        parts.append(c.assign(kind="cover13f"))
    out = pd.concat(parts, ignore_index=True)
    out["sic"] = out["sic"].astype("string")
    for col in ("entries", "value"):
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out.to_parquet(os.path.join(HERE, "external.parquet"), index=False)
    size = os.path.getsize(os.path.join(HERE, "external.parquet")) / 1e6
    print(f"external.parquet: {len(out)} rows, {out.shape[1]} columns, {size:.1f} MB")


if __name__ == "__main__":
    main()
