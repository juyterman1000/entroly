"""Two-stage arXiv Mathematics Scanner & Playwright Deep-Reader for Entroly.

Why two stages instead of clicking 4,700+ links sequentially in a browser:
1. Clicking 4,744+ `/abs/` or `/pdf/` links one-by-one takes ~3+ hours and triggers
   arXiv's automated crawler IP blocks (arXiv ToS prohibits bulk browser scraping).
2. Stage 1 scans ALL month entries in seconds via either:
   - `--mode api` (Official sanctioned `export.arxiv.org/api/query` with `submittedDate`
     filtered to Entroly-relevant math categories `math.ST`, `math.OC`, `math.PR`,
     `cs.IT`, `math.LO`, `math.NA`, `stat.ML` — returns full abstracts in bulk XML), or
   - `--mode playwright` (Navigates `/list/math/YYYY-MM?skip=0&show=2000` so all
     ~5,000 entries load in 3-4 listing pages instead of 100, reconstructing MathJax
     `<script type="math/tex">` titles and filtering subjects before clicking).
3. Stage 2 (`--deep-read-top K`) uses Playwright to navigate to the shortlisted
   papers' `/abs/` and `https://arxiv.org/html/...` links, extracting full abstracts
   and theorem statements, and ranking concrete Entroly subsystem matches.

Compliance & safety:
- Enforces >= 3.0s polite delay between network requests per arXiv API guidelines.
- Fail-closed anti-bot guard: immediately halts and reports if HTTP 403/429 or any
  CAPTCHA / human-verification challenge is encountered (never attempts bypass).

Examples:
    # Fast sanctioned scan of September 2026 math papers + Playwright deep-read top 8:
    python scripts/arxiv_entroly_scanner.py --month 2026-09 --mode hybrid --deep-read-top 8

    # Pure API bulk scan of all September 2026 relevant math papers (fastest, ~10-20s):
    python scripts/arxiv_entroly_scanner.py --month 2026-09 --mode api --max-api-results 600

    # Pure Playwright navigation on `/list/math/2026-09?skip=0&show=2000` + click top 5:
    python scripts/arxiv_entroly_scanner.py --month 2026-09 --mode playwright --deep-read-top 5
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path

ARXIV_USER_AGENT = (
    "EntrolyMathResearchScanner/1.0 (local academic triage; polite >=3s rate limit)"
)

# Primary & cross-listed subjects with realistic mathematical transfer to Entroly:
RELEVANT_SUBJECT_CODES: frozenset[str] = frozenset(
    {
        "math.ST",  # Statistics Theory (e-values, sequential tests, conformal, high-dim)
        "stat.TH",
        "stat.ML",  # Machine Learning theory
        "stat.ME",  # Methodology
        "math.OC",  # Optimization and Control (submodular, mirror descent, CBFs, DRO)
        "math.PR",  # Probability (martingales, concentration, Ville, Markov chains)
        "cs.IT",    # Information Theory (rate-distortion, IB, coding, MDL)
        "math.IT",
        "math.LO",  # Logic (verification, decidability, type systems, lattices)
        "cs.LO",
        "cs.LG",    # Learning theory cross-lists in math
        "cs.DS",    # Data Structures and Algorithms (knapsack, streaming, sketching)
        "math.CO",  # Combinatorics (matroids, submodular set functions, hypergraphs)
        "math.NA",  # Numerical Analysis (randomized NLA, preconditioners, low-rank)
    }
)

# Weighted keyword rubric mapped directly to Entroly subsystems:
ENTROLY_PILLARS: dict[str, dict[str, object]] = {
    "e_process_sequential_testing": {
        "target_modules": [
            "entroly/e_value.py",
            "entroly/verified_meta_optimizer.py",
            "entroly/witness.py",
        ],
        "keywords": {
            "e-value": 5.0,
            "e-values": 5.0,
            "e-process": 6.0,
            "e-processes": 6.0,
            "e-detector": 6.0,
            "e-detectors": 6.0,
            "test supermartingale": 6.0,
            "ville": 5.0,
            "anytime-valid": 6.0,
            "anytime valid": 5.5,
            "optional stopping": 4.5,
            "confidence sequence": 5.0,
            "confidence sequences": 5.0,
            "betting": 3.5,
            "conformal prediction": 5.0,
            "conformal martingale": 6.0,
            "conformal martingales": 6.0,
            "conformal risk": 5.5,
            "conformalized": 5.0,
            "conformal inference": 5.0,
            "false discovery": 3.0,
            "family-wise": 3.0,
            "sequential test": 4.0,
            "sequential hypothesis": 4.5,
            "sequential change": 5.0,
            "intersection-union": 4.5,
        },
    },
    "submodular_knapsack_selection": {
        "target_modules": ["entroly-engine/src/knapsack_sds.rs", "entroly-qccr/src/lib.rs"],
        "keywords": {
            "submodular": 5.5,
            "knapsack": 5.0,
            "maximum coverage": 4.5,
            "facility location": 4.5,
            "matroid": 3.0,
            "greedy": 2.5,
            "curvature": 2.0,
            "diminishing returns": 4.0,
            "streaming submodular": 6.0,
            "subset selection": 4.5,
        },
    },
    "online_learning_dro_control": {
        "target_modules": [
            "entroly/online_learner.py",
            "entroly/verified_meta_optimizer.py",
            "entroly/self_improving.py",
        ],
        "keywords": {
            "mirror descent": 5.0,
            "bregman": 5.0,
            "online newton": 5.5,
            "distributionally robust": 5.5,
            "ambiguity set": 4.5,
            "cvar": 4.0,
            "wasserstein": 2.5,
            "kl-divergence": 3.5,
            "dynamic regret": 5.0,
            "non-stationary": 4.0,
            "nonstationary": 4.0,
            "information-directed sampling": 6.0,
            "information ratio": 5.0,
            "control barrier": 5.5,
            "forward invariance": 4.5,
            "meta-learning": 4.0,
            "bandit": 3.5,
        },
    },
    "compression_kv_budgeting": {
        "target_modules": ["entroly/pac_kv.py", "entroly-qccr/src/lib.rs"],
        "keywords": {
            "rate-distortion": 5.0,
            "information bottleneck": 5.5,
            "pac-bayes": 5.0,
            "pac-bayesian": 5.0,
            "kv cache": 6.0,
            "context compression": 6.0,
            "heavy hitter": 4.0,
            "sketching": 3.5,
            "quantization": 3.0,
            "minimum description length": 4.5,
        },
    },
    "provenance_formal_verification": {
        "target_modules": [
            "entroly/memory.py",
            "entroly/memory_portable.py",
            "entroly/esg.py",
        ],
        "keywords": {
            "provenance": 4.5,
            "information flow": 4.5,
            "non-interference": 5.0,
            "merkle": 4.5,
            "proof-carrying": 5.5,
            "formal verification": 4.0,
            "soundness": 3.0,
            "authority lattice": 5.5,
        },
    },
}

WARNING_PATTERNS = re.compile(
    r"(withdrawn|incorrect result|substantial text overlap|text overlap with|erratum|corrigendum)",
    re.IGNORECASE,
)

CAPTCHA_SIGNALS = (
    "g-recaptcha",
    "hcaptcha",
    "cf-turnstile",
    "verify you are human",
    "unusual traffic",
    "recaptcha/api",
)


@dataclass
class ArxivPaperCandidate:
    arxiv_id: str
    title: str
    authors: list[str]
    primary_subject: str
    subjects: list[str]
    abs_url: str
    pdf_url: str
    html_url: str = ""
    comments: str = ""
    abstract: str = ""
    extracted_theorems: list[str] = field(default_factory=list)
    quality_warning: str = ""
    relevance_score: float = 0.0
    matched_pillars: dict[str, float] = field(default_factory=dict)
    matched_terms: list[str] = field(default_factory=list)
    recommended_entroly_targets: list[str] = field(default_factory=list)


# ── Clean HTML Parser for `/list/math/YYYY-MM` (Handles MathJax) ───────


class _ArxivTitleCleaner(HTMLParser):
    """Nesting-aware HTML cleaner for MathJax-rendered arXiv `.list-title` blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_tex_script = False
        self._tex_buf: list[str] = []
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if self._skip_depth > 0:
            self._skip_depth += 1
            return
        cls = attr_map.get("class", "")
        if t == "span" and ("MathJax" in cls or "descriptor" in cls):
            self._skip_depth = 1
            return
        if t == "script" and "math/tex" in attr_map.get("type", "").lower():
            self._in_tex_script = True
            self._tex_buf.clear()

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._in_tex_script and t == "script":
            self._in_tex_script = False
            tex = "".join(self._tex_buf).strip()
            if tex:
                self._parts.append(f"${tex}$")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_tex_script:
            self._tex_buf.append(data)
        else:
            self._parts.append(data)

    def result(self) -> str:
        return re.sub(r"\s+", " ", "".join(self._parts)).strip()


def clean_arxiv_title_html(raw_inner_html: str) -> str:
    """Reconstruct clean LaTeX title from arXiv `/list/` HTML with nested MathJax spans."""
    cleaner = _ArxivTitleCleaner()
    cleaner.feed(raw_inner_html)
    cleaner.close()
    return cleaner.result()


def parse_arxiv_list_html(
    page_html: str, base_url: str = "https://arxiv.org"
) -> tuple[int, list[ArxivPaperCandidate]]:
    """Parse `<dl id="articles"><dt>...</dt><dd>...</dd></dl>` from arXiv `/list/` HTML."""
    m_tot = re.search(r"Total of\s+([\d,]+)\s+entries", page_html, re.IGNORECASE)
    total_entries = int(m_tot.group(1).replace(",", "")) if m_tot else 0

    dl_match = re.search(
        r'<dl[^>]*id=["\']articles["\'][^>]*>(.*?)</dl>',
        page_html,
        re.DOTALL | re.IGNORECASE,
    )
    body = dl_match.group(1) if dl_match else page_html

    dts = re.findall(r"<dt\b[^>]*>(.*?)</dt>", body, re.DOTALL | re.IGNORECASE)
    dds = re.findall(r"<dd\b[^>]*>(.*?)</dd>", body, re.DOTALL | re.IGNORECASE)

    papers: list[ArxivPaperCandidate] = []
    for dt_raw, dd_raw in zip(dts, dds):
        abs_m = re.search(r'<a[^>]*href=["\'](/abs/([^"\'?#]+))["\']', dt_raw, re.IGNORECASE)
        if not abs_m:
            continue
        abs_rel, arxiv_id = abs_m.group(1), abs_m.group(2).strip()
        pdf_m = re.search(r'<a[^>]*href=["\'](/pdf/[^"\']+)["\']', dt_raw, re.IGNORECASE)
        html_m = re.search(
            r'<a[^>]*href=["\'](https?://arxiv\.org/html/[^"\']+)["\']',
            dt_raw,
            re.IGNORECASE,
        )

        title_m = re.search(
            r'<div[^>]*class=["\'][^"\']*list-title[^"\']*["\'][^>]*>(.*?)</div>',
            dd_raw,
            re.DOTALL | re.IGNORECASE,
        )
        title = clean_arxiv_title_html(title_m.group(1)) if title_m else arxiv_id

        authors_m = re.search(
            r'<div[^>]*class=["\'][^"\']*list-authors[^"\']*["\'][^>]*>(.*?)</div>',
            dd_raw,
            re.DOTALL | re.IGNORECASE,
        )
        authors = (
            [
                html.unescape(re.sub(r"<[^>]+>", "", a)).strip()
                for a in re.findall(r"<a\b[^>]*>(.*?)</a>", authors_m.group(1), re.DOTALL)
            ]
            if authors_m
            else []
        )

        comments_m = re.search(
            r'<div[^>]*class=["\'][^"\']*list-comments[^"\']*["\'][^>]*>(.*?)</div>',
            dd_raw,
            re.DOTALL | re.IGNORECASE,
        )
        comments = ""
        if comments_m:
            c_clean = re.sub(
                r'<span[^>]*class=["\']descriptor["\'][^>]*>.*?</span>',
                "",
                comments_m.group(1),
                flags=re.DOTALL | re.IGNORECASE,
            )
            comments = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", c_clean))).strip()

        subj_m = re.search(
            r'<div[^>]*class=["\'][^"\']*list-subjects[^"\']*["\'][^>]*>(.*?)</div>',
            dd_raw,
            re.DOTALL | re.IGNORECASE,
        )
        subjects_raw = ""
        primary_subj = ""
        if subj_m:
            prim_m = re.search(
                r'<span[^>]*class=["\'][^"\']*primary-subject[^"\']*["\'][^>]*>(.*?)</span>',
                subj_m.group(1),
                re.DOTALL | re.IGNORECASE,
            )
            if prim_m:
                primary_subj = html.unescape(re.sub(r"<[^>]+>", "", prim_m.group(1))).strip()
            s_clean = re.sub(
                r'<span[^>]*class=["\']descriptor["\'][^>]*>.*?</span>',
                "",
                subj_m.group(1),
                flags=re.DOTALL | re.IGNORECASE,
            )
            subjects_raw = re.sub(
                r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s_clean))
            ).strip()

        subj_codes = re.findall(r"\(([a-z\-]+(?:\.[A-Z]{2})?)\)", subjects_raw)
        if not subj_codes and primary_subj:
            subj_codes = [primary_subj]

        warn_m = WARNING_PATTERNS.search(comments)
        paper = ArxivPaperCandidate(
            arxiv_id=arxiv_id,
            title=title,
            authors=authors,
            primary_subject=primary_subj or (subj_codes[0] if subj_codes else ""),
            subjects=subj_codes,
            abs_url=urllib.parse.urljoin(base_url, abs_rel),
            pdf_url=(
                urllib.parse.urljoin(base_url, pdf_m.group(1))
                if pdf_m
                else f"{base_url}/pdf/{arxiv_id}"
            ),
            html_url=html_m.group(1) if html_m else f"https://arxiv.org/html/{arxiv_id}",
            comments=comments,
            quality_warning=warn_m.group(0) if warn_m else "",
        )
        score_paper_for_entroly(paper)
        papers.append(paper)

    return total_entries, papers


# ── Mathematical Relevance Scorer for Entroly ──────────────────────────


def _has_term(text: str, phrase: str) -> bool:
    """Match ``phrase`` with strict token boundaries so ``e-value`` never matches
    ``measure-valued`` and ``ville`` never matches ``Liouville``."""
    pat = rf"(?<![a-z0-9\-]){re.escape(phrase)}(?![a-z0-9\-])"
    return re.search(pat, text) is not None


def score_paper_for_entroly(paper: ArxivPaperCandidate) -> float:
    """Score a paper's title, abstract, theorems, and subject codes against Entroly pillars."""
    haystack_title = paper.title.lower()
    haystack_body = (paper.abstract + " " + " ".join(paper.extracted_theorems)).lower()

    has_rel_subj = any(code in RELEVANT_SUBJECT_CODES for code in paper.subjects)
    pillar_scores: dict[str, float] = {}
    matched_terms: list[str] = []
    targets: list[str] = []

    for pillar_name, spec in ENTROLY_PILLARS.items():
        p_score = 0.0
        kw_map: dict[str, float] = spec["keywords"]  # type: ignore[assignment]
        for phrase, weight in kw_map.items():
            in_title = _has_term(haystack_title, phrase)
            in_body = _has_term(haystack_body, phrase)
            if in_title or in_body:
                # Title hits carry 1.8x weight; abstract/theorem hits carry 1.0x weight:
                p_score += weight * (1.8 if in_title else 0.0) + weight * (
                    1.0 if in_body else 0.0
                )
                matched_terms.append(phrase)
        if p_score > 0.0:
            pillar_scores[pillar_name] = round(p_score, 2)
            for mod in spec["target_modules"]:  # type: ignore[attr-defined]
                if mod not in targets:
                    targets.append(mod)

    total = sum(pillar_scores.values())
    if has_rel_subj and total > 0.0:
        total *= 1.25
    elif has_rel_subj and not paper.abstract:
        # Listing-only pre-filter bonus so relevant subjects with general titles survive to abstract check:
        total += 1.0
    if paper.quality_warning:
        total *= 0.35  # Penalize papers with admin overlap or correctness warnings

    paper.relevance_score = round(total, 3)
    paper.matched_pillars = pillar_scores
    paper.matched_terms = sorted(set(matched_terms))
    paper.recommended_entroly_targets = targets
    return paper.relevance_score


# ── Stage 1A: Fast Sanctioned arXiv Atom API Bulk Scanner ──────────────


def scan_month_via_arxiv_api(
    month: str,
    *,
    max_results: int = 400,
    batch_size: int = 200,
    delay_sec: float = 3.1,
) -> list[ArxivPaperCandidate]:
    """Query ``export.arxiv.org/api/query`` for ``YYYY-MM`` across Entroly-relevant math categories."""
    m = re.fullmatch(r"(\d{4})-(\d{2})", month.strip())
    if not m:
        raise ValueError("month must be YYYY-MM, e.g. 2026-09")
    year, mon = int(m.group(1)), int(m.group(2))
    days_in_month = 30 if mon in (4, 6, 9, 11) else (29 if mon == 2 else 31)
    date_range = f"[{year:04d}{mon:02d}010000 TO {year:04d}{mon:02d}{days_in_month:02d}2359]"

    cats = ["math.ST", "math.OC", "math.PR", "cs.IT", "math.LO", "math.NA"]
    cat_clause = " OR ".join(f"cat:{c}" for c in cats)
    search_query = f"({cat_clause}) AND submittedDate:{date_range}"

    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    collected: dict[str, ArxivPaperCandidate] = {}
    start = 0

    while start < max_results:
        take = min(batch_size, max_results - start)
        params = urllib.parse.urlencode(
            {
                "search_query": search_query,
                "start": start,
                "max_results": take,
                "sortBy": "submittedDate",
                "sortOrder": "ascending",
            }
        )
        url = f"https://export.arxiv.org/api/query?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": ARXIV_USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                status = getattr(resp, "status", 200)
                if status in (403, 429):
                    raise RuntimeError(
                        f"STOPPED (fail-closed): arXiv API returned HTTP {status}; respecting rate limit."
                    )
                xml_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 429):
                raise RuntimeError(
                    f"STOPPED (fail-closed): arXiv API HTTP {exc.code}; respecting rate limit."
                ) from None
            raise

        root = ET.fromstring(xml_bytes)
        entries = root.findall("atom:entry", ns)
        if not entries:
            break

        for ent in entries:
            id_text = (ent.findtext("atom:id", default="", namespaces=ns) or "").strip()
            arxiv_id = id_text.rsplit("/abs/", 1)[-1]
            arxiv_id_base = re.sub(r"v\d+$", "", arxiv_id)
            title = re.sub(
                r"\s+", " ", (ent.findtext("atom:title", default="", namespaces=ns) or "")
            ).strip()
            summary = re.sub(
                r"\s+", " ", (ent.findtext("atom:summary", default="", namespaces=ns) or "")
            ).strip()
            comments = re.sub(
                r"\s+", " ", (ent.findtext("arxiv:comment", default="", namespaces=ns) or "")
            ).strip()
            authors = [
                (a.findtext("atom:name", default="", namespaces=ns) or "").strip()
                for a in ent.findall("atom:author", ns)
            ]
            subj_codes = [
                c.attrib.get("term", "")
                for c in ent.findall("atom:category", ns)
                if c.attrib.get("term")
            ]
            prim_el = ent.find("arxiv:primary_category", ns)
            prim_code = (
                prim_el.attrib.get("term", "")
                if prim_el is not None
                else (subj_codes[0] if subj_codes else "")
            )

            warn_m = WARNING_PATTERNS.search(comments)
            cand = ArxivPaperCandidate(
                arxiv_id=arxiv_id_base,
                title=title,
                authors=authors,
                primary_subject=prim_code,
                subjects=subj_codes,
                abs_url=f"https://arxiv.org/abs/{arxiv_id_base}",
                pdf_url=f"https://arxiv.org/pdf/{arxiv_id_base}",
                html_url=f"https://arxiv.org/html/{arxiv_id}",
                comments=comments,
                abstract=summary,
                quality_warning=warn_m.group(0) if warn_m else "",
            )
            score_paper_for_entroly(cand)
            collected[arxiv_id_base] = cand

        start += len(entries)
        if len(entries) < take or start >= max_results:
            break
        time.sleep(max(3.0, delay_sec))

    return sorted(collected.values(), key=lambda p: p.relevance_score, reverse=True)


# ── Stage 1B & Stage 2: Playwright Browser Navigator & Deep Reader ─────


def _assert_no_antibot_gate(page_content: str, status_code: int | None, url: str) -> None:
    """Fail-closed check: never solve, wait out, or bypass CAPTCHAs or 403/429 blocks."""
    if status_code in (403, 429):
        raise RuntimeError(f"BLOCKED (HTTP {status_code}) at {url} — stopping immediately per policy.")
    low = page_content.lower()
    for sig in CAPTCHA_SIGNALS:
        if sig in low:
            raise RuntimeError(
                f"BLOCKED by anti-bot/CAPTCHA challenge ({sig!r}) at {url} — stopping immediately."
            )


def scan_listing_with_playwright(
    month: str,
    *,
    category: str = "math",
    page_size: int = 2000,
    max_pages: int = 4,
    headless: bool = True,
    delay_sec: float = 3.2,
) -> list[ArxivPaperCandidate]:
    """Navigate ``https://arxiv.org/list/{category}/{month}?skip=...&show=2000`` with Playwright."""
    from playwright.sync_api import sync_playwright

    all_papers: dict[str, ArxivPaperCandidate] = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=headless)
        context = browser.new_context(user_agent=ARXIV_USER_AGENT)
        page = context.new_page()
        try:
            skip = 0
            for page_idx in range(max_pages):
                url = f"https://arxiv.org/list/{category}/{month}?skip={skip}&show={page_size}"
                resp = page.goto(url, wait_until="domcontentloaded", timeout=45_000)
                content = page.content()
                _assert_no_antibot_gate(content, resp.status if resp else None, url)

                total_entries, batch = parse_arxiv_list_html(content)
                for p in batch:
                    all_papers[p.arxiv_id] = p

                skip += page_size
                if not batch or (total_entries and skip >= total_entries):
                    break
                if page_idx + 1 < max_pages:
                    time.sleep(max(3.0, delay_sec))
        finally:
            context.close()
            browser.close()

    return sorted(all_papers.values(), key=lambda p: p.relevance_score, reverse=True)


def deep_read_shortlist_with_playwright(
    shortlist: list[ArxivPaperCandidate],
    *,
    top_k: int = 8,
    headless: bool = True,
    delay_sec: float = 3.2,
) -> list[ArxivPaperCandidate]:
    """Use Playwright to open each shortlisted paper's `/abs/` and `/html/` link,
    extracting full abstract + Theorem/Proposition statements and re-scoring."""
    from playwright.sync_api import sync_playwright

    targets = shortlist[: max(0, int(top_k))]
    if not targets:
        return shortlist

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=headless)
        context = browser.new_context(user_agent=ARXIV_USER_AGENT)
        page = context.new_page()
        try:
            for idx, cand in enumerate(targets):
                if not cand.abstract:
                    resp = page.goto(cand.abs_url, wait_until="domcontentloaded", timeout=35_000)
                    content = page.content()
                    _assert_no_antibot_gate(content, resp.status if resp else None, cand.abs_url)
                    loc = page.locator("blockquote.abstract")
                    if loc.count() > 0:
                        raw_abs = loc.first.inner_text()
                        cand.abstract = re.sub(
                            r"^Abstract:\s*", "", raw_abs, flags=re.IGNORECASE
                        ).strip()
                    html_loc = page.locator("a[href*='arxiv.org/html/'], a[href^='/html/']")
                    if html_loc.count() > 0:
                        href = html_loc.first.get_attribute("href") or ""
                        if href:
                            cand.html_url = urllib.parse.urljoin("https://arxiv.org", href)
                    time.sleep(max(3.0, delay_sec))

                if cand.html_url:
                    resp_h = page.goto(cand.html_url, wait_until="domcontentloaded", timeout=35_000)
                    status_h = resp_h.status if resp_h else None
                    if status_h and status_h not in (404, 410):
                        content_h = page.content()
                        _assert_no_antibot_gate(content_h, status_h, cand.html_url)
                        thm_els = page.locator(".ltx_theorem")
                        n_thms = min(6, thm_els.count())
                        extracted: list[str] = []
                        for t_i in range(n_thms):
                            txt = re.sub(r"\s+", " ", thm_els.nth(t_i).inner_text()).strip()
                            if txt:
                                extracted.append(txt[:480])
                        cand.extracted_theorems = extracted

                score_paper_for_entroly(cand)
                if idx + 1 < len(targets):
                    time.sleep(max(3.0, delay_sec))
        finally:
            context.close()
            browser.close()

    return sorted(shortlist, key=lambda p: p.relevance_score, reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan monthly arXiv Mathematics papers for Entroly improvements."
    )
    parser.add_argument(
        "--month", default="2026-09", help="Target month in YYYY-MM format (default: 2026-09)"
    )
    parser.add_argument(
        "--mode",
        choices=("api", "playwright", "hybrid"),
        default="hybrid",
        help="'api' = fast official Atom API; 'playwright' = /list/ browser walk + deep read; 'hybrid' = API scan + Playwright HTML theorem reader",
    )
    parser.add_argument(
        "--max-api-results", type=int, default=400, help="Max entries to pull in API mode"
    )
    parser.add_argument(
        "--deep-read-top",
        type=int,
        default=5,
        help="Number of top candidates to deep-read in Playwright",
    )
    parser.add_argument(
        "--delay-sec", type=float, default=3.1, help="Courtesy delay between requests (>= 3.0s)"
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Launch visible Chromium browser instead of headless",
    )
    parser.add_argument("--out", default="", help="Optional output JSON path")
    args = parser.parse_args()

    if args.mode in ("api", "hybrid"):
        print(
            f"[Stage 1] Scanning arXiv {args.month} via official Atom API (max={args.max_api_results})...",
            file=sys.stderr,
        )
        ranked = scan_month_via_arxiv_api(
            args.month,
            max_results=args.max_api_results,
            delay_sec=args.delay_sec,
        )
    else:
        print(
            f"[Stage 1] Scanning https://arxiv.org/list/math/{args.month}?show=2000 via Playwright...",
            file=sys.stderr,
        )
        ranked = scan_listing_with_playwright(
            args.month,
            headless=not args.headed,
            delay_sec=args.delay_sec,
        )

    positive = [p for p in ranked if p.relevance_score > 1.5]
    print(
        f"[Stage 1] Scored {len(ranked)} entries; {len(positive)} matched Entroly math pillars.",
        file=sys.stderr,
    )

    if args.mode in ("playwright", "hybrid") and args.deep_read_top > 0 and positive:
        print(
            f"[Stage 2] Deep-reading top {min(args.deep_read_top, len(positive))} papers via Playwright...",
            file=sys.stderr,
        )
        positive = deep_read_shortlist_with_playwright(
            positive,
            top_k=args.deep_read_top,
            headless=not args.headed,
            delay_sec=args.delay_sec,
        )

    top_report = [asdict(p) for p in positive[:25]]
    out_json = json.dumps(
        {
            "month": args.month,
            "mode": args.mode,
            "total_scanned": len(ranked),
            "matched_count": len(positive),
            "top_candidates": top_report,
        },
        indent=2,
        ensure_ascii=False,
    )
    if args.out:
        Path(args.out).write_text(out_json, encoding="utf-8")
        print(f"Saved report to {args.out}", file=sys.stderr)
    else:
        print(out_json)


if __name__ == "__main__":
    main()
