#!/usr/bin/env python3
"""
pdf_to_mdx.py — Convert devotional PDFs to MDX with language detection and translation grouping.

Features
- Reads a single PDF or a folder of PDFs
- Detects language (English / Latin / Spanish) from filename hints and content
- Generates MDX with front-matter fields used by your Gatsby site:
    title, localized_title, category, slug, date, lastMod, mdx_file,
    translation_key, language
- Converts V./R. (or ℣/℟) lines to your format:
      > Versicle line
      
      `Response line`
- Wraps all asterisks (*) as <span className="#####">*</span> so your prose CSS turns them red
- Preserves single newlines inside paragraphs as <br />
- Writes an index JSON summarizing outputs to help you review

Usage
  pip install pdfplumber langdetect Unidecode
  python pdf_to_mdx.py ./pdfs ./src/mds --category devotions
  python pdf_to_mdx.py ./one.pdf ./src/mds

Notes
- Latin is not reliably detected by common language detectors, so we include heuristic tokens.
- translation_key ties multiple languages of the same devotion. It’s derived from filename/title with language words removed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

# Optional deps (error with helpful message if missing on use)
try:
    import pdfplumber
except Exception:  # pragma: no cover
    pdfplumber = None  # type: ignore

try:
    from langdetect import detect
except Exception:  # pragma: no cover
    detect = None  # type: ignore

try:
    from unidecode import unidecode
except Exception:  # pragma: no cover
    def unidecode(s: str) -> str:
        return s


LANG_HINTS = {
    "english": ["english", "en", "ingles", "inglés"],
    "latin": ["latin", "latine", "latina", "la"],
    "spanish": ["spanish", "espanol", "español", "es"],
}
LANG_ORDER = ["english", "latin", "spanish"]


def slugify(s: str) -> str:
    s = unidecode(s)
    s = s.lower().strip()
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"[\s_-]+", "-", s).strip("-")
    return s or "untitled"


def infer_language_from_name(name: str) -> Optional[str]:
    n = name.lower()
    for lang, hints in LANG_HINTS.items():
        for h in hints:
            if re.search(rf"(^|[\W_]){re.escape(h)}([\W_]|$)", n):
                return lang
    return None


def detect_language(text: str) -> str:
    low = text.lower()

    # Heuristics for Latin common in devotions
    latin_tokens = [
        "ora pro nobis",
        "domine",
        "amen",
        "sancti",
        "sancta",
        "maria",
        "jesu",
        "iesu",
        "nobis",
        "spiritus",
        "patris",
        "filio",
        "gloria",
        "benedicta",
        "omnibus",
        "dominum",
        "oratio",
    ]
    if any(tok in low for tok in latin_tokens):
        return "latin"

    if detect:
        try:
            code = detect(text)
            if code.startswith("en"):
                return "english"
            if code.startswith("es"):
                return "spanish"
            # Latin not generally returned; fall through to heuristics
        except Exception:
            pass

    # Simple English hints
    if re.search(r"\b(the|and|of|lord|pray|jesus|mary|holy|saint|amen)\b", low):
        return "english"

    # Latin-ish endings as a weak fallback
    if re.search(r"\b(us|um|ae|is|ibus|am|as|os|orum|arum)\b", low):
        return "latin"

    return "english"


def strip_language_tokens(s: str) -> str:
    n = s.lower()
    for hints in LANG_HINTS.values():
        for h in hints:
            n = re.sub(rf"(^|[\W_]){re.escape(h)}([\W_]|$)", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    return n


def compute_translation_key(path: Path, title: str) -> str:
    base = strip_language_tokens(path.stem)
    base_title = strip_language_tokens(title)
    compound = (base or "") + "::" + (base_title or "")
    norm = slugify(compound)
    if not norm or len(norm) < 6:
        # fallback: hash title to avoid collisions
        h = hashlib.sha1(title.encode("utf-8", errors="ignore")).hexdigest()[:10]
        norm = f"doc-{h}"
    return norm


def extract_text_from_pdf(pdf_path: Path) -> str:
    if not pdfplumber:
        raise SystemExit("pdfplumber is required. Install with: pip install pdfplumber")
    texts: List[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            try:
                t = page.extract_text() or ""
            except Exception:
                t = ""
            t = t.strip()
            if t:
                texts.append(t)
    return "\n\n".join(texts)


def iter_lines(text: str) -> Iterable[str]:
    for raw in text.splitlines():
        yield raw.strip()


def guess_title(all_text: str) -> str:
    # Look at the first ~12 non-empty lines for a good title
    cands: List[Tuple[int, int, str]] = []
    i = 0
    for ln in iter_lines(all_text):
        if not ln:
            continue
        if len(ln) < 3 or len(ln) > 120:
            continue
        if re.fullmatch(r"\d{1,4}", ln):
            continue
        score = 0
        if re.fullmatch(r"[A-Z0-9\s'’:,.\-]+", ln) and re.search(r"[A-Z]", ln):
            score += 2
        if ln.istitle():
            score += 1
        if any(k in ln.lower() for k in ["prayer", "litany", "rosary", "novena", "memorare"]):
            score += 1
        cands.append((score, i, ln))
        i += 1
        if i >= 12:
            break
    if cands:
        cands.sort(key=lambda x: (-x[0], x[1]))
        return cands[0][2]
    # fallback: first non-empty line
    for ln in iter_lines(all_text):
        if ln:
            return ln
    return "Untitled Devotion"


def wrap_red_stars(text: str) -> str:
    # Replace all '*' with a JSX span (MDX-safe)
    return text.replace("*", '<span className="#####">*</span>')


def convert_vr_blocks(text: str) -> str:
    """
    Convert patterns like:
      V. Something
      R. Something
    or  ℣ Something / ℟ Something
    into your MDX structure:
      > Something
    
      `Something`
    """
    out: List[str] = []
    buffer: List[str] = []
    prev_v: Optional[str] = None

    for ln in iter_lines(text):
        m_v = re.match(r"^(V\.|℣)\s*(.+)$", ln, flags=re.I)
        m_r = re.match(r"^(R\.|℟)\s*(.+)$", ln, flags=re.I)

        if m_v:
            # Flush any buffered paragraph text
            if buffer:
                out.append(" ".join(buffer))
                buffer = []
            prev_v = m_v.group(2).strip()
            continue

        if m_r and prev_v is not None:
            out.append(f"> {prev_v}\n\n`{m_r.group(2).strip()}`\n")
            prev_v = None
            continue

        # Not a V/R line
        if prev_v is not None:
            # V. without immediate R.; emit V. as paragraph
            out.append(prev_v)
            prev_v = None

        if ln:
            buffer.append(ln)
        else:
            if buffer:
                out.append(" ".join(buffer))
                buffer = []

    if buffer:
        out.append(" ".join(buffer))
    return "\n\n".join(out).strip()


def paragraphize(text: str) -> str:
    """
    Split into paragraphs on blank lines.
    - If a paragraph starts with '> ' or '`', leave it as-is (it's a V/R block we emitted)
    - Otherwise, wrap paragraph in <p>…</p> and convert single line breaks to <br />
    - Always wrap asterisks to red spans
    """
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    mdx_parts: List[str] = []
    for p in paras:
        if p.startswith("> ") or p.startswith("`") or p.startswith("<blockquote"):
            mdx_parts.append(p)
            continue
        lines_clean = [ln.strip() for ln in p.splitlines() if ln.strip()]
        html = "<br />\n".join(lines_clean)
        mdx_parts.append(f"<p>{wrap_red_stars(html)}</p>")
    return "\n\n".join(mdx_parts)


def make_frontmatter(
    title: str,
    category: str,
    language: str,
    translation_key: str,
    slug: str,
) -> str:
    today = str(date.today())
    fm = f"""---
title: "{title.replace('"','\\\"')}"
localized_title: "{title.replace('"','\\\"')}"
description: ""
keywords: ""
mdx_file: "src/mds/{slug}.mdx"
category: "{category}"
slug: "/{slug}"
date: "{today}"
lastMod: "{today}"
translation_key: "{translation_key}"
language: "{language}"
---
"""
    return fm


def to_mdx(title: str, category: str, language: str, translation_key: str, body: str) -> Tuple[str, str]:
    slug = slugify(title)
    fm = make_frontmatter(title, category, language, translation_key, slug)
    return fm + "\n" + f"# {title}\n\n{body}\n", slug


@dataclass
class Result:
    file: str
    title: str
    language: str
    translation_key: str
    slug: str
    mdx_file: str


def process_pdf(pdf_path: Path, outdir: Path, category: str) -> Result:
    raw = extract_text_from_pdf(pdf_path)
    title = guess_title(raw)
    # Language: filename hint first, else content detection
    lang = infer_language_from_name(pdf_path.stem) or detect_language(raw[:4000])
    # translation_key: filename (without language words) + title (without language words)
    key = compute_translation_key(pdf_path, title)
    # Convert text to MDX body
    vr = convert_vr_blocks(raw)
    body = paragraphize(vr)
    mdx, slug = to_mdx(title, category, lang, key, body)

    out_path = outdir / f"{slug}.mdx"
    out_path.write_text(mdx, encoding="utf-8")

    return Result(
        file=str(pdf_path),
        title=title,
        language=lang,
        translation_key=key,
        slug=f"/{slug}",
        mdx_file=str(out_path),
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Convert devotional PDFs to MDX with language detection and translation grouping."
    )
    ap.add_argument("src", help="PDF file or directory")
    ap.add_argument("outdir", help="Output directory for .mdx files")
    ap.add_argument("--category", default="devotions", help='Front-matter category (default: "devotions")')
    args = ap.parse_args()

    src = Path(args.src)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    results: List[Result] = []
    if src.is_dir():
        for pdf in sorted(src.glob("*.pdf")):
            try:
                results.append(process_pdf(pdf, outdir, args.category))
                print("OK", pdf.name)
            except Exception as e:
                print("ERR", pdf.name, "->", e)
    else:
        try:
            results.append(process_pdf(src, outdir, args.category))
            print("OK", src.name)
        except Exception as e:
            print("ERR", src.name, "->", e)

    # Write index
    index_path = outdir / "_devotions_index.json"
    index_payload = [r.__dict__ for r in results]
    index_path.write_text(json.dumps(index_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote index:", index_path)


if __name__ == "__main__":
    main()
