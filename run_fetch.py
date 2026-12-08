"""run_fetch.py: ask once for the SEC contact, then run fetch_edgar.py and fetch_13f_cover.py in turn
(cached files are not downloaded again)."""
import os

if "@" not in os.environ.get("SEC_USER_AGENT", ""):
    os.environ["SEC_USER_AGENT"] = input(
        "SEC requires a contact in the User-Agent. Type 'Your Name your@email' and press Enter: ").strip()

import fetch_13f_cover  # noqa: E402
import fetch_edgar  # noqa: E402

fetch_edgar.main()
fetch_13f_cover.main()
