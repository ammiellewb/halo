"""Policy texts from their public sources: CMS coverage determinations (public domain, code tables left out) and the
MIT-licensed tau2-bench service policies, written as one record per policy to data/policies_<source>.jsonl."""

import argparse
import csv
import html
import json
import logging
import re

from settings import DATA_DIR, configure_logging

logger = logging.getLogger(__name__)

CMS_DIR = DATA_DIR / "sources/cms"
TAU2_DIR = DATA_DIR / "sources/tau2"
TAU2_FILES = {
    "airline": "https://raw.githubusercontent.com/sierra-research/tau2-bench/main/data/tau2/domains/airline/policy.md",
    "retail": "https://raw.githubusercontent.com/sierra-research/tau2-bench/main/data/tau2/domains/retail/policy.md",
    "telecom": "https://raw.githubusercontent.com/sierra-research/tau2-bench/main/data/tau2/domains/telecom/main_policy.md",
}
MIN_WORDS = 120
MAX_WORDS = 2400
# Every DME LCD opens with the same statutory preamble; the criteria start after it.
LCD_PREAMBLE_END = re.compile(
    r"defined by the following coverage indications, limitations and/or medical necessity\.\s*", re.I
)
TAG = re.compile(r"<[^>]+>")
SPACE = re.compile(r"[ \t ]+")

csv.field_size_limit(1 << 30)


def clean_html(raw: str) -> str:
    text = html.unescape(raw or "")
    text = re.sub(r"</(p|li|tr|h\d|div)>|<br\s*/?>", "\n", text, flags=re.I)
    text = TAG.sub(" ", text)
    text = SPACE.sub(" ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def lcd_records() -> list[dict]:
    with open(CMS_DIR / "current_lcd/csv/lcd.csv", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "A"]
    records = []
    for r in rows:
        text = clean_html(r["indication"])
        match = LCD_PREAMBLE_END.search(text)
        if match:
            text = text[match.end() :]
        records.append(
            {
                "policy_id": f"lcd-{r['lcd_id']}",
                "title": r["title"],
                "source": "cms_lcd",
                "source_url": f"https://www.cms.gov/medicare-coverage-database/view/lcd.aspx?lcdid={r['lcd_id']}&ver={r['lcd_version']}",
                "domain": "medicare_coverage",
                "text": text,
            }
        )
    return records


def ncd_records() -> list[dict]:
    with open(CMS_DIR / "ncd/csv/ncd_trkg.csv", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not r["NCD_trmntn_dt"].strip()]
    records = []
    for r in rows:
        text = clean_html(r["indctn_lmtn"])
        description = clean_html(r["itm_srvc_desc"])
        if description:
            text = f"{description}\n\n{text}"
        records.append(
            {
                "policy_id": f"ncd-{r['NCD_id']}-{r['NCD_vrsn_num']}",
                "title": r["NCD_mnl_sect_title"],
                "source": "cms_ncd",
                "source_url": f"https://www.cms.gov/medicare-coverage-database/view/ncd.aspx?ncdid={r['NCD_id']}&ncdver={r['NCD_vrsn_num']}",
                "domain": "medicare_coverage",
                "text": text,
            }
        )
    return records


def tau2_records() -> list[dict]:
    """Each top-level section of a tau2 policy is one record, so the transfer set holds policies of training length."""
    records = []
    for domain, url in TAU2_FILES.items():
        text = (TAU2_DIR / f"{domain}.md").read_text()
        sections = re.split(r"\n(?=## )", text)
        for i, section in enumerate(sections):
            heading = section.splitlines()[0].lstrip("# ").strip() if section.strip() else ""
            records.append(
                {
                    "policy_id": f"tau2-{domain}-{i}",
                    "title": f"{domain} policy: {heading}",
                    "source": "tau2",
                    "source_url": url,
                    "domain": f"tau2_{domain}",
                    "text": section.strip(),
                }
            )
    return records


def within_length(record: dict) -> bool:
    return MIN_WORDS <= len(record["text"].split()) <= MAX_WORDS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", default="cms_lcd,cms_ncd,tau2")
    args = parser.parse_args()
    configure_logging()
    builders = {"cms_lcd": lcd_records, "cms_ncd": ncd_records, "tau2": tau2_records}
    for source in args.sources.split(","):
        records = builders[source]()
        kept = [r for r in records if within_length(r)]
        out = DATA_DIR / f"policies_{source}.jsonl"
        with open(out, "w") as f:
            for r in kept:
                f.write(json.dumps(r) + "\n")
        logger.info(
            "%s: %d records, %d within %d-%d words -> %s", source, len(records), len(kept), MIN_WORDS, MAX_WORDS, out
        )


if __name__ == "__main__":
    main()
