"""Assemble Golden v2 and the AIME reference corpus in a local directory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
import json
import re
from pathlib import Path
import subprocess
from urllib.parse import urljoin


class ExamPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_payload = False
        self.payload = []

    def handle_starttag(self, tag, attrs):
        if tag == "script" and dict(attrs).get("id") == "__NEXT_DATA__":
            self.in_payload = True

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_payload = False

    def handle_data(self, data):
        if self.in_payload:
            self.payload.append(data)


def fetch_problem(url):
    try:
        content = subprocess.check_output(
            [
                "curl", "--fail", "--silent", "--show-error", "--location",
                "--max-time", "30", "--retry", "2", url,
            ],
        )
        page = ExamPage()
        page.feed(content.decode("utf-8"))
        question = json.loads("".join(page.payload))["props"]["pageProps"]["q"]["question"]
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"Could not load the AIME statement from {url}") from error
    if not isinstance(question, str) or not question.strip():
        raise RuntimeError(f"No AIME statement at {url}")
    return re.sub(
        r'(src=")(/[^"]+)"',
        lambda match: f'{match[1]}{urljoin(url, match[2])}"',
        question,
    )


def hydrate(rows, statements):
    return [
        row if "problem" in row else dict(row, problem=statements[row["source"]])
        for row in rows
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = Path(__file__).parent
    golden, exams = (
        [json.loads(line) for line in (data / name).read_text().splitlines()]
        for name in ("golden-v2.jsonl", "aime-five-exams.jsonl")
    )
    urls = sorted({row["source"] for row in golden + exams if "problem" not in row})
    with ThreadPoolExecutor(max_workers=6) as pool:
        statements = dict(zip(urls, pool.map(fetch_problem, urls), strict=True))

    args.output.mkdir(parents=True, exist_ok=True)
    golden_rows = hydrate(golden, statements)
    (args.output / "golden-v2.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in golden_rows)
    )
    (args.output / "aime-five-exams.json").write_text(
        json.dumps(hydrate(exams, statements), ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
