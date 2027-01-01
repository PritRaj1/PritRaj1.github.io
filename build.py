from __future__ import annotations

import argparse
import math
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import markdown
import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape

SLUG_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", flags=re.DOTALL)
DISPLAY_MATH_RE = re.compile(r"(?s)\$\$.*?\$\$")
RAW_HTML_BLOCK_RE = re.compile(
    r"(?is)"
    r"(?:<style\b[^>]*>.*?</style>\s*)*"
    r"(?:<figure\b[^>]*>.*?</figure>"
    r"|<svg\b[^>]*>.*?</svg>"
    r"|<div\b[^>]*\bclass=[\"'][^\"']*\bvideo-embed\b[^\"']*[\"'][^>]*>.*?</div>"
    r"|<iframe\b[^>]*>.*?</iframe>)"
)


class _TextExtractor(HTMLParser):
    """Extract plain text from HTML without regex tag stripping."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"style", "script"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"style", "script"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def text(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self._parts)).strip()


@dataclass(frozen=True)
class Post:
    title: str
    slug: str
    published_on: date
    summary: str
    body_html: str
    toc_html: str
    reading_minutes: int


def validate_slug(slug: str) -> str:
    normalized = slug.strip().lower()
    if not SLUG_PATTERN.fullmatch(normalized):
        raise ValueError(
            f"Invalid slug {slug!r}: expected lowercase kebab-case [a-z0-9]+(-[a-z0-9]+)*."
        )
    return normalized


def resolve_safe_output_path(output_dir: Path, slug: str) -> Path:
    valid_slug = validate_slug(slug)
    base_resolved = output_dir.resolve()
    target = (base_resolved / f"{valid_slug}.html").resolve()
    if target.parent != base_resolved:
        raise ValueError(
            f"Unsafe output path resolved outside target directory: {target}"
        )
    return target


def parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter using yaml.safe_load."""
    match = FRONTMATTER_RE.match(raw)
    if not match:
        return {}, raw

    parsed = yaml.safe_load(match.group(1))
    if parsed is None:
        return {}, match.group(2)
    if not isinstance(parsed, dict):
        raise TypeError("Frontmatter root must be a YAML mapping.")

    return parsed, match.group(2)


def parse_date_value(value: Any, fallback: date) -> date:
    """Canonicalise frontmatter date values into datetime.date."""
    if value is None:
        return fallback
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value.strip()[:10])
    raise ValueError(f"Unsupported date value: {value!r}")


def render_markdown(markdown_text: str) -> tuple[str, str]:
    raw_blocks: list[str] = []
    math_blocks: list[str] = []

    def _stash_raw(match: re.Match[str]) -> str:
        idx = len(raw_blocks)
        raw_blocks.append(match.group(0).strip())
        return f"\n\nOZAKIRAWHTMLBLOCK{idx}ENDTOKEN\n\n"

    def _stash_math(match: re.Match[str]) -> str:
        idx = len(math_blocks)
        math_blocks.append(match.group(0).strip())
        return f"\n\nOZAKIDISPLAYMATH{idx}ENDTOKEN\n\n"

    protected_markdown = RAW_HTML_BLOCK_RE.sub(_stash_raw, markdown_text)
    protected_markdown = DISPLAY_MATH_RE.sub(_stash_math, protected_markdown)

    md = markdown.Markdown(
        extensions=[
            "extra",
            "fenced_code",
            "sane_lists",
            "smarty",
            "toc",
        ],
    )
    rendered = md.convert(protected_markdown)
    toc_html = getattr(md, "toc", "")

    for idx, block in enumerate(math_blocks):
        token = f"OZAKIDISPLAYMATH{idx}ENDTOKEN"
        rendered = re.sub(
            rf"(?:<p>\s*)?{re.escape(token)}(?:\s*</p>)?",
            lambda _m, b=block: b,
            rendered,
        )

    for idx, block in enumerate(raw_blocks):
        token = f"OZAKIRAWHTMLBLOCK{idx}ENDTOKEN"
        rendered = re.sub(
            rf"(?:<p>\s*)?{re.escape(token)}(?:\s*</p>)?",
            lambda _m, b=block: b,
            rendered,
        )

    return rendered, toc_html


def derive_summary(body_html: str, max_chars: int = 180) -> str:
    """Derive a clean summary using HTMLParser rather than regex."""
    parser = _TextExtractor()
    parser.feed(body_html)
    parser.close()
    plain = parser.text()
    if len(plain) <= max_chars:
        return plain
    return plain[:max_chars].rsplit(" ", 1)[0].rstrip(".,;:") + "…"


def estimate_reading_minutes(body_html: str, wpm: int = 220) -> int:
    parser = _TextExtractor()
    parser.feed(body_html)
    parser.close()
    words = re.findall(r"\b\w+\b", parser.text())
    return max(1, math.ceil(len(words) / wpm))


def load_posts(posts_dir: Path) -> list[Post]:
    """Load and validate Markdown posts from posts_dir."""
    if not posts_dir.exists():
        return []

    posts: list[Post] = []
    for md_path in sorted(posts_dir.glob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        meta, markdown_body = parse_frontmatter(raw)

        raw_slug = meta.get("slug") or re.sub(r"^\d{4}-\d{2}-\d{2}-", "", md_path.stem)
        slug = validate_slug(str(raw_slug))

        title = str(meta.get("title") or slug.replace("-", " ").title()).strip()
        published_on = parse_date_value(meta.get("date"), fallback=date.today())
        body_html, toc_html = render_markdown(markdown_body)

        raw_summary = meta.get("summary")
        summary = str(raw_summary).strip() if raw_summary else derive_summary(body_html)
        reading_minutes = estimate_reading_minutes(body_html)

        posts.append(
            Post(
                title=title,
                slug=slug,
                published_on=published_on,
                summary=summary,
                body_html=body_html,
                toc_html=toc_html,
                reading_minutes=reading_minutes,
            )
        )

    posts.sort(key=lambda p: (p.published_on, p.slug), reverse=False)
    return posts


def build_site(ozaki_dir: Path, output_dir: Path) -> None:
    """Render post and index templates into a staging directory, then sync HTML files."""
    posts_dir = ozaki_dir / "posts"
    env = Environment(
        loader=FileSystemLoader(ozaki_dir),
        autoescape=select_autoescape(["html", "xml"]),
    )
    post_tpl = env.get_template("post.html")
    index_tpl = env.get_template("index_template.html")

    posts = load_posts(posts_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="ozaki12-build-") as tmp_str:
        stage_dir = Path(tmp_str)

        for i, post in enumerate(posts):
            prev_post = posts[i - 1] if i > 0 else None
            next_post = posts[i + 1] if i + 1 < len(posts) else None

            staged_post_file = resolve_safe_output_path(stage_dir, post.slug)
            staged_post_file.write_text(
                post_tpl.render(
                    post=post,
                    title=post.title,
                    published_on=post.published_on.isoformat(),
                    body_html=post.body_html,
                    toc_html=post.toc_html,
                    has_toc=bool(post.toc_html and "<li" in post.toc_html),
                    reading_minutes=post.reading_minutes,
                    prev_post=prev_post,
                    next_post=next_post,
                ),
                encoding="utf-8",
            )

        staged_index = (stage_dir / "index.html").resolve()
        staged_index.write_text(
            index_tpl.render(posts=posts),
            encoding="utf-8",
        )

        active_post_names = {
            resolve_safe_output_path(output_dir, p.slug).name for p in posts
        }
        protected_files = {"index.html"}

        for existing_html in output_dir.glob("*.html"):
            if existing_html.name in protected_files:
                continue
            if existing_html.name not in active_post_names:
                existing_html.unlink()

        for staged_file in stage_dir.glob("*.html"):
            target_file = (
                resolve_safe_output_path(output_dir, staged_file.stem)
                if staged_file.stem != "index"
                else (output_dir / "index.html")
            )
            shutil.copy2(staged_file, target_file)


def main() -> None:
    default_ozaki = Path(__file__).resolve().parent / "ozaki12"
    default_out = default_ozaki / "dist"
    parser = argparse.ArgumentParser(description="Build OZAKI¹² static HTML.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=default_ozaki,
        help="Source directory containing templates and posts/",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_out,
        help="Output subdirectory for generated HTML (defaults to ozaki12/dist)",
    )
    args = parser.parse_args()
    build_site(args.dir, args.out_dir)


if __name__ == "__main__":
    main()
