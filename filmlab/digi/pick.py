"""Static HTML comparison page for choosing a LUT.

Renders one representative crop under every available LUT plus the
original, embeds the JPEGs as base64, and writes a single self-contained
HTML file — open it locally, click a look, copy the command.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image

from ..core.color import to_u8
from ..core.lut import CubeLUT, list_luts
from .lutapp import apply_look, read_image

_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>filmlab lut pick</title>
<style>
 body {{ background:#1a1a1d; color:#ddd; font:14px -apple-system,sans-serif;
        margin:24px; }}
 h1 {{ font-size:18px; font-weight:600; }}
 .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(340px,1fr));
         gap:14px; }}
 .card {{ background:#242428; border-radius:8px; overflow:hidden; }}
 .card img {{ width:100%; display:block; }}
 .card .bar {{ display:flex; justify-content:space-between; padding:8px 12px; }}
 .card .name {{ font-weight:600; }}
 .card code {{ color:#8ab4f8; font-size:12px; cursor:pointer; }}
 .card code:hover {{ text-decoration:underline; }}
</style></head><body>
<h1>{title} — {n} looks</h1>
<div class="grid">{cards}</div>
<script>
 document.querySelectorAll('code').forEach(el => el.onclick = () => {{
   navigator.clipboard.writeText(el.dataset.cmd);
   el.textContent = 'copied!';
 }});
</script></body></html>
"""


def _b64_jpeg(arr_u8: np.ndarray, quality: int = 88) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr_u8, "RGB").save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def pick_page(image: str, out_html: str, max_side: int = 1100) -> list[Path]:
    img = read_image(Path(image))
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = (
            np.asarray(
                Image.fromarray(to_u8(img), "RGB").resize((int(w * s), int(h * s)), Image.LANCZOS),
                dtype=np.float32,
            )
            / 255.0
        )

    cards = []
    luts = list_luts()

    def card(name: str, arr: np.ndarray, cmd: str) -> str:
        b64 = _b64_jpeg(to_u8(arr))
        return (
            f'<div class="card"><img src="data:image/jpeg;base64,{b64}">'
            f'<div class="bar"><span class="name">{name}</span>'
            f'<code data-cmd="{cmd}">{cmd}</code></div></div>'
        )

    cards.append(card("original", img, "—"))
    for lut_path in luts:
        lut = CubeLUT(lut_path)
        out = apply_look(img, lut)
        cards.append(
            card(lut_path.stem, out, f"filmlab lut apply &lt;DIR&gt; --lut {lut_path.stem}")
        )

    html = _PAGE.format(title=Path(image).name, n=len(luts) + 1, cards="\n".join(cards))
    out = Path(out_html)
    out.write_text(html, encoding="utf-8")
    return luts
