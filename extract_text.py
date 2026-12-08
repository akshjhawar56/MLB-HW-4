"""extract_text.py: cut a business description out of each cached EDGAR document (run once, offline).

  10-K            -> Item 1 "Business"
  20-F            -> Item 4 "Information on the Company"
  S-1/F-1/S-11/.. -> "Prospectus Summary" (Form 10: "Information Statement Summary")
Boilerplate lines (forward-looking-statement warnings, page numbers) are dropped and the first WORDS
words of the section are kept. The company's own name is replaced by "the Company", so a language
model embeds what the business does, not what it may remember about the name.
Output: cache/texts.parquet (stock_id, role, form, filing_date, url, sic, section, n_words, text).
"""
import html
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
WORDS = 1200

SECTION = {
    "annual10k": [r"(?:^|\n)\s*items?\s*1\s*[\.\:\-]?\s*(?:and\s*2\.?\s*)?business\b",
                  r"(?:^|\n)\s*business\s*\n\s*(?:overview|general|our company|company background|description)\b"],
    "annual20f": [r"(?:^|\n)\s*item\s*4\s*[\.\:\-]?\s*information\s+on\s+the\s+company"],
    "prospectus": [r"(?:^|\n)\s*prospectus\s+summary", r"(?:^|\n)\s*information\s+statement\s+summary",
                   r"(?:^|\n)\s*offering\s+circular\s+summary", r"(?:^|\n)\s*summary\s*\n",
                   r"(?:^|\n)\s*our\s+company\s*\n", r"(?:^|\n)\s*overview\s*\n"],
}
END = {
    "annual10k": r"\n\s*item\s*1a\s*[\.\:\-]?\s*risk\s+factors",
    "annual20f": r"\n\s*item\s*4a\s*[\.\:\-]?\s*unresolved",
    "prospectus": r"\n\s*(?:summary\s+(?:of\s+)?risk\s+factors|the\s+offering)\s*\n",
}
TOC_WORDS = [r"risk\s+factors", r"use\s+of\s+proceeds", r"dividend\s+policy", r"capitalization", r"dilution",
             r"item\s*1a", r"item\s*2\b", r"properties", r"legal\s+proceedings", r"management", r"underwriting"]
BOILER = re.compile(r"(?i)forward-looking|private securities litigation reform|incorporated (?:herein )?by reference|"
                    r"table of contents|^\s*(?:page\s*)?\d{1,3}\s*$")
SUFFIX = r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|holdings?|group|n\.?v|s\.?a|ag|se|the)\b\.?"
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                        "•": " ", "●": " ", " ": " ", "​": " "})


def decode(b):
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("cp1252", errors="replace")


def html_to_text(raw):
    raw = re.sub(r"(?is)<ix:header>.*?</ix:header>", " ", raw)
    raw = re.sub(r"(?is)<(script|style|head)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?is)<div[^>]*display:\s*none[^>]*>.*?</div>", " ", raw)
    raw = re.sub(r"(?i)<(br|/p|/div|/tr|/li|/h\d|/table)[^>]*>", "\n", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    txt = html.unescape(raw).translate(QUOTES)
    txt = re.sub(r"[ \t\r\f\v]+", " ", txt)
    txt = re.sub(r"\n\s*\n+", "\n", txt)
    return txt


GENERIC = re.compile(
    r"(?i)this summary|this prospectus|this (?:annual )?report|this offering circular|this information statement|"
    r"you should (?:carefully )?read|before (?:deciding|making|investing)|unless (?:otherwise|the context)|"
    r"we refer to|refers? to |the terms? \"|as used (?:in|herein)|forward-looking|incorporated (?:herein )?by reference|"
    r"market(?:,)? (?:and |or )?industry data|trademarks?|service marks?|trade names?|copyrights?|"
    r"emerging growth company|smaller reporting company|controlled company|see \"|risk factors|"
    r"website|www\.|https?://|sec\.gov|form 10-k|form 20-f|herein|hereof|registrant")


def clean_sentences(seg):
    """Drop generic sentences (disclaimers, definitions, cross-references) that describe no business."""
    sents = re.split(r"(?<=[\.\?\!])\s+(?=[A-Z\"(])", seg.replace("\n", " "))
    return " ".join(x for x in sents if not GENERIC.search(x))


def is_toc(window):
    w = window.lower()
    return sum(bool(re.search(p, w)) for p in TOC_WORDS) >= 4


def find_section(txt, kind):
    low = txt.lower()
    for pat in SECTION[kind]:
        for m in re.finditer(pat, low):
            start = m.start()
            if is_toc(low[start:start + 1500]):
                continue
            body = txt[start:]
            e = re.search(END[kind], body[200:].lower())
            seg = body[: 200 + e.start()] if e else body
            seg = "\n".join(line for line in seg[:200000].split("\n") if not BOILER.search(line))
            words = clean_sentences(seg).split()
            if len(words) < 250:
                continue
            return pat, " ".join(words[:WORDS])
    # fallback: skip the cover and table of contents
    seg = "\n".join(line for line in txt[int(0.04 * len(txt)):][:300000].split("\n") if not BOILER.search(line))
    return "fallback", " ".join(clean_sentences(seg).split()[:WORDS])


def scrub_name(text, name, ticker):
    core = re.sub(SUFFIX, " ", name.lower().replace(",", " ").replace("/", " "))
    core = re.sub(r"[^a-z0-9&\.\-' ]", " ", core)
    core = re.sub(r"\s+", " ", core).strip(" .")
    pats = []
    if len(core) >= 3:
        pats.append(re.escape(core).replace(r"\ ", r"[\s\-]+"))
        first = core.split()[0]
        if len(first) >= 4 and first not in {"first", "american", "general", "united", "national", "international",
                                             "global", "applied", "central", "commercial", "smart", "black", "park"}:
            pats.append(re.escape(first))
    out = text
    for p in pats:
        out = re.sub(rf"(?i)\b{p}(?:[\s,]+(?:inc|corp|corporation|ltd|plc|llc|n\.v|s\.a|co)\.?)?(?:'s)?\b", "the Company", out)
    if isinstance(ticker, str) and len(ticker) >= 3:
        out = re.sub(rf"\b{re.escape(ticker)}\b", "the Company", out)
    return out


def main():
    comp = pd.read_csv(os.path.join(HERE, "data", "companies.csv"), dtype=str).set_index("stock_id")
    idx = pd.read_csv(os.path.join(CACHE, "edgar_index.csv"), dtype=str)
    rows = []
    for r in idx.itertuples():
        path = os.path.join(HERE, r.doc_path)
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            txt = html_to_text(decode(f.read()))
        kind = "annual10k" if r.form.startswith("10-K") else "annual20f" if r.form in ("20-F", "40-F") else "prospectus"
        section, text = find_section(txt, kind)
        c = comp.loc[r.stock_id]
        text = scrub_name(text, c.company_name, c.ticker)
        sic_f = getattr(r, "sic_filing", None)
        sic = sic_f if isinstance(sic_f, str) and sic_f.strip() else r.sic_current
        rows.append({"stock_id": r.stock_id, "role": r.role, "form": r.form, "filing_date": r.filing_date,
                     "url": r.url, "sic": str(sic).split(".")[0], "sic_dated": isinstance(sic_f, str),
                     "section": section, "n_words": len(text.split()), "text": text})
    out = pd.DataFrame(rows)
    out.to_parquet(os.path.join(CACHE, "texts.parquet"), index=False)
    print(out.groupby(["role", "section"]).size())
    print("short texts:", out[out.n_words < 400][["stock_id", "role", "form", "n_words"]].to_string())


if __name__ == "__main__":
    main()
