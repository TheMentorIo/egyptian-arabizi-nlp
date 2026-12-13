"""Generate HarfBuzz-shaped Arabic example table PNG for LaTeX pdflatex report."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT_PATH = Path(__file__).resolve().parent / "figures/arabic_examples.png"

ROWS = [
    # (Category, Input Franco, Output Arabic, Reference / Note, Exact/Badge)
    (
        "PDF #1",
        "ana 3ayz aroo7 el gam3a",
        "أنا عايز أروح الجامعة",
        "أنا عايز أروح الجامعة",
        "EXACT",
    ),
    (
        "PDF #2",
        "enta 3amel eh?",
        "انت عامل ايه؟",
        "أنت عامل إيه؟",
        "HAMZA",
    ),
    (
        "PDF #3",
        "ana mesh fahm el mawdoo3",
        "أنا مش فاهم الموضوع",
        "أنا مش فاهم الموضوع",
        "EXACT",
    ),
    (
        "PDF #4",
        "momken tesa3edny?",
        "ممكن تساعدني؟",
        "ممكن تساعدني؟",
        "EXACT",
    ),
    (
        "Eng-Franco",
        "org book computer w10 le-shahr",
        "أورج بوك كمبيوتر و10 لشهر",
        "0% Latin leftover",
        "PASS",
    ),
    (
        "Context",
        "el omam el mota7eda w 2arda mqadasa",
        "الأمم المتحدة وأرض مقدسة",
        "Resolves omam / 2arda",
        "PASS",
    ),
    (
        "Tanween",
        "enno mesh keda khales, lsa awi w dayman",
        "إنه مش كده خالص، لسه أوي ودايماً",
        "Preserves tanween + dialects",
        "PASS",
    ),
    (
        "Protected",
        "visit https://example.com/path?x=1 on 2020-05-19 at 3:49 pm",
        "فيزيت https://example.com/path?x=1 أون 2020-05-19 أت 3:49 pm",
        "Verbatim URL / date / time copy",
        "PASS",
    ),
]


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words = text.split(" ")
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip() if cur else w
        bbox = draw.textbbox((0, 0), cand, font=font)
        if (bbox[2] - bbox[0]) <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [text]


def _has_arabic(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06ff" for ch in text)


def _draw_mixed_rtl(
    draw: ImageDraw.ImageDraw,
    right_x: int,
    y: int,
    text: str,
    font_ar: ImageFont.FreeTypeFont,
    font_lat: ImageFont.FreeTypeFont,
    fill: str,
) -> None:
    """Draw mixed Arabic + ASCII URL/number lines without missing-glyph tofu boxes."""
    import re

    # Group contiguous non-Arabic runs (e.g., "3:49 pm") so they stay LTR while the sentence flows RTL
    runs = re.findall(r"[\u0600-\u06ff][\u0600-\u06ff\s،؟؛]*|[^\u0600-\u06ff]+", text)
    cur_x = right_x
    for run in runs:
        tok = run.strip()
        if not tok:
            cur_x -= 10
            continue
        use_ar = _has_arabic(tok)
        f = font_ar if use_ar else font_lat
        y_off = y if use_ar else y + 6
        kw = {"direction": "rtl"} if use_ar else {}
        bbox = draw.textbbox((0, 0), tok, font=f, **kw)
        tw = bbox[2] - bbox[0]
        draw.text((cur_x, y_off), tok, font=f, fill=fill, anchor="ra", **kw)
        cur_x -= tw + 12


def build_figure(out_path: Path = OUT_PATH) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = 2200
    margin_x = 30
    pad_y = 22
    col_x = [margin_x, 220, 910, 1520, 1980, w - margin_x]

    font_hdr = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
    font_lat = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 25)
    font_mono = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 23)
    font_ar = ImageFont.truetype("/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf", 28)
    font_badge = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)

    dummy = Image.new("RGB", (w, 100), "white")
    dd = ImageDraw.Draw(dummy)

    row_layouts = []
    total_h = 85  # header height + top margin
    for cat, fr, out_ar, ref, badge in ROWS:
        fr_lines = _wrap_text(dd, fr, font_mono, col_x[2] - col_x[1] - 28)
        out_lines = [out_ar] if _has_arabic(out_ar) and "http" in out_ar else _wrap_text(
            dd, out_ar, font_ar if _has_arabic(out_ar) else font_lat, col_x[3] - col_x[2] - 28
        )
        # Wrap long mixed Arabic+URL lines neatly across 2 clean lines
        if "http" in out_ar:
            parts = out_ar.split(" أون ")
            if len(parts) == 2:
                out_lines = [parts[0], "أون " + parts[1]]
        ref_lines = _wrap_text(dd, ref, font_ar if _has_arabic(ref) else font_lat, col_x[4] - col_x[3] - 28)
        max_lines = max(len(fr_lines), len(out_lines), len(ref_lines), 1)
        row_h = max(68, max_lines * 42 + 24)
        row_layouts.append((cat, fr_lines, out_lines, ref_lines, badge, row_h))
        total_h += row_h

    total_h += pad_y
    img = Image.new("RGB", (w, total_h), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    # Header bar
    hdr_top = 12
    hdr_bot = 74
    draw.rectangle([margin_x, hdr_top, w - margin_x, hdr_bot], fill="#1B365D")
    headers = [
        (col_x[0] + 14, "Case"),
        (col_x[1] + 14, "Input (Egyptian Arabizi / Franco)"),
        (col_x[2] + 14, "sentence_transformer Output"),
        (col_x[3] + 14, "Reference / Property"),
        (col_x[4] + 18, "Status"),
    ]
    for hx, title in headers:
        draw.text((hx, hdr_top + 15), title, font=font_hdr, fill="#FFFFFF")

    y = hdr_bot
    for idx, (cat, fr_lines, out_lines, ref_lines, badge, row_h) in enumerate(row_layouts):
        bg = "#F8FAFC" if idx % 2 == 1 else "#FFFFFF"
        draw.rectangle([margin_x, y, w - margin_x, y + row_h], fill=bg, outline="#CBD5E1", width=1)
        draw.text((col_x[0] + 14, y + 18), cat, font=font_badge, fill="#1E293B")

        for li, line in enumerate(fr_lines):
            draw.text((col_x[1] + 14, y + 18 + li * 40), line, font=font_mono, fill="#0F172A")

        for li, line in enumerate(out_lines):
            is_ar = _has_arabic(line)
            if is_ar and any("a" <= ch.lower() <= "z" or "0" <= ch <= "9" for ch in line):
                _draw_mixed_rtl(draw, col_x[3] - 18, y + 12 + li * 42, line, font_ar, font_mono, "#0F172A")
            elif is_ar:
                draw.text(
                    (col_x[3] - 18, y + 12 + li * 42),
                    line,
                    font=font_ar,
                    fill="#0F172A",
                    anchor="ra",
                    direction="rtl",
                )
            else:
                draw.text((col_x[2] + 14, y + 16 + li * 40), line, font=font_mono, fill="#0F172A")

        for li, line in enumerate(ref_lines):
            is_ar = _has_arabic(line)
            f_use = font_ar if is_ar else font_lat
            if is_ar:
                draw.text(
                    (col_x[4] - 18, y + 12 + li * 42),
                    line,
                    font=f_use,
                    fill="#334155",
                    anchor="ra",
                    direction="rtl",
                )
            else:
                draw.text((col_x[3] + 14, y + 16 + li * 40), line, font=f_use, fill="#334155")

        badge_bg = "#DCFCE7" if badge in ("EXACT", "PASS") else "#FEF9C3"
        badge_fg = "#166534" if badge in ("EXACT", "PASS") else "#854D0E"
        bx1, by1, bx2, by2 = col_x[4] + 18, y + 15, col_x[5] - 18, y + 53
        draw.rounded_rectangle([bx1, by1, bx2, by2], radius=8, fill=badge_bg, outline=badge_fg, width=1)
        draw.text(((bx1 + bx2) // 2, (by1 + by2) // 2), badge, font=font_badge, fill=badge_fg, anchor="mm")

        for x_sep in col_x[1:-1]:
            draw.line([x_sep, y, x_sep, y + row_h], fill="#E2E8F0", width=1)
        y += row_h

    draw.rectangle([margin_x, hdr_top, w - margin_x, y], outline="#94A3B8", width=2)
    img.save(out_path, dpi=(300, 300))
    return out_path


if __name__ == "__main__":
    p = build_figure()
    print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KB)")
