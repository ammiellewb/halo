"""Fetch a fresh set of policies for evaluation only: Washington Apple Health (Medicaid) drug coverage criteria PDFs
through Firecrawl, each saved as markdown under data/sources/wa_medicaid/. They are state copyrighted, so they stay out
of the released dataset and serve as the judges' fresh-item check."""

import argparse
import json
import logging
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from settings import DATA_DIR, configure_logging, load_env_file

logger = logging.getLogger(__name__)

LISTING = "https://www.hca.wa.gov/billers-providers-partners/program-information-providers/apple-health-medicaid-drug-coverage-criteria"
OUT_DIR = DATA_DIR / "sources/wa_medicaid"


def firecrawl(url: str, formats: list[str]) -> dict:
    request = urllib.request.Request(
        "https://api.firecrawl.dev/v1/scrape",
        data=json.dumps({"url": url, "formats": formats}).encode(),
        headers={"Authorization": "Bearer " + os.environ["FIRECRAWL_API_KEY"], "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)["data"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    configure_logging()
    load_env_file()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    listing = firecrawl(LISTING, ["links"])
    links = sorted({link for link in listing.get("links", []) if link.lower().endswith(".pdf") and "/assets/" in link})
    if args.limit:
        links = links[: args.limit]
    logger.info("%d criteria PDFs listed", len(links))
    for i, link in enumerate(links, 1):
        name = re.sub(r"[^A-Za-z0-9]+", "-", urllib.parse.unquote(link.rsplit("/", 1)[-1]).removesuffix(".pdf")).strip(
            "-"
        )
        target = OUT_DIR / f"{name}.md"
        if target.exists():
            continue
        page = None
        for attempt in range(5):
            try:
                page = firecrawl(link, ["markdown"])
                break
            except Exception as e:  # noqa: BLE001 - a rate limit or one PDF's failure must not stop the batch
                logger.warning("%s (attempt %d): %s", link, attempt + 1, str(e)[:80])
                time.sleep(15 * (attempt + 1))
        if page is None:
            continue
        target.write_text(
            json.dumps({"url": link, "title": name.replace("-", " "), "markdown": page.get("markdown", "")})
        )
        if i % 10 == 0:
            logger.info("%d/%d fetched", i, len(links))
        time.sleep(4)
    logger.info("done: %d files under %s", len(list(OUT_DIR.glob("*.md"))), OUT_DIR)


if __name__ == "__main__":
    main()
