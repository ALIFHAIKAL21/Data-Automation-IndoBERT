"""
Generate clean, high-resolution ML portfolio diagrams and empirical charts.

- Flowcharts & system demos are rendered via headless Chrome (HTML/CSS + SVG
  orthogonal connectors + crisp monochrome icons) at 3x scale.
- Empirical distribution & training charts are rendered in Matplotlib using
  Scopus/IEEE academic serif styling directly from split JSONs & trainer_state.json.

Outputs (saved under gambar/):
  1. flowchart_end_to_end.png
  2. flowchart_dataset_training.png
  3. dataset_distributions.png
  4. training_loss_and_checkpoints.png
  5. demo_stage1_ner_extraction.png
  6. demo_stage2_spc_reconciliation.png
  7. ui_streamlit_preview.png (extracted from /paper/)
"""

from __future__ import annotations

import html
import json
import subprocess
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import numpy as np
from PIL import Image, ImageChops


ROOT_DIR = Path(__file__).resolve().parent.parent
GAMBAR_DIR = ROOT_DIR / "gambar"
PAPER_DOCX = ROOT_DIR / "paper" / "DRAFT+JURNAL+-+ALIF+HAIKAL+1.docx"

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

# Crisp monochrome Lucide-style SVG icons
ICONS = {
    "database": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/></svg>',
    "tag": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2H2v10l9.29 9.29c.94.94 2.48.94 3.42 0l6.58-6.58c.94-.94.94-2.48 0-3.42L12 2Z"/><path d="M7 7h.01"/></svg>',
    "link": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M9 17H7A5 5 0 0 1 7 7h2"/><path d="M15 7h2a5 5 0 1 1 0 10h-2"/><line x1="8" x2="16" y1="12" y2="12"/></svg>',
    "cpu": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/></svg>',
    "check": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>',
    "chat": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/><path d="M8 9h8"/><path d="M8 13h6"/></svg>',
    "filter": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/></svg>',
    "table": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v18"/><rect width="18" height="18" x="3" y="3" rx="2"/><path d="M3 9h18"/><path d="M3 15h18"/></svg>',
    "branch": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><line x1="6" x2="6" y1="3" y2="15"/><circle cx="18" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M18 9a9 9 0 0 1-9 9"/></svg>',
    "shield": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10"/><path d="m9 12 2 2 4-4"/></svg>',
    "merge": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><circle cx="18" cy="18" r="3"/><circle cx="6" cy="6" r="3"/><path d="M6 21V9a9 9 0 0 0 9 9"/></svg>',
}


def _find_browser() -> Path:
    for p in CHROME_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("Chrome or Edge executable not found for headless rendering.")


BASE_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  background: #ffffff;
  color: #111827;
  font-family: "Segoe UI", Calibri, Arial, sans-serif;
  padding: 24px;
}
.canvas {
  position: relative;
  background: #ffffff;
  margin: 0 auto;
}
.chart-title {
  text-align: center;
  font-family: "Georgia", "Times New Roman", serif;
  font-size: 18px;
  font-weight: 700;
  color: #0F172A;
  margin-bottom: 20px;
}
.group-box {
  position: relative;
  border: 1.5px dashed #334155;
  border-radius: 10px;
  padding: 26px 26px 22px 26px;
  background: transparent;
}
.group-tag {
  position: absolute;
  top: -10px;
  left: 20px;
  background: #ffffff;
  padding: 0 10px;
  font-family: "Georgia", "Times New Roman", serif;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: #16365D;
  text-transform: uppercase;
  z-index: 6;
}
.card {
  background: #ffffff;
  border: 1.6px solid #111827;
  border-radius: 6px;
  overflow: hidden;
  position: relative;
  z-index: 4;
}
.card-hdr {
  background: #16365D;
  color: #ffffff;
  padding: 9px 14px;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  font-family: "Georgia", "Times New Roman", serif;
  font-size: 12.5px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
.card-hdr.left {
  justify-content: flex-start;
}
.card-hdr.slate {
  background: #2B4158;
}
.card-hdr.decision {
  background: #334155;
}
.card-body {
  padding: 14px 16px;
  font-size: 13.6px;
  line-height: 1.5;
  color: #1E293B;
  background: #ffffff;
}
.card-body ol {
  padding-left: 18px;
}
.card-body li {
  margin-bottom: 4px;
}
.card-body li:last-child {
  margin-bottom: 0;
}
.center-text {
  text-align: center;
}
b, strong {
  color: #0F172A;
}
svg.connectors {
  position: absolute;
  top: 0;
  left: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
  z-index: 3;
}
.edge-pill {
  position: absolute;
  background: #ffffff;
  border: 1.2px solid #334155;
  border-radius: 4px;
  padding: 2px 8px;
  font-size: 11px;
  font-weight: 700;
  color: #16365D;
  z-index: 5;
  text-align: center;
  line-height: 1.3;
  white-space: nowrap;
}
"""


CONNECTOR_JS = """
<script>
function drawConnectors() {
  const canvas = document.getElementById('canvas');
  const svg = document.getElementById('connectors');
  const crect = canvas.getBoundingClientRect();
  svg.style.left = (crect.left + window.scrollX) + 'px';
  svg.style.top = (crect.top + window.scrollY) + 'px';
  svg.style.width = crect.width + 'px';
  svg.style.height = crect.height + 'px';
  svg.setAttribute('viewBox', `0 0 ${crect.width} ${crect.height}`);

  function box(id) {
    const r = document.getElementById(id).getBoundingClientRect();
    return {
      left: r.left - crect.left,
      right: r.right - crect.left,
      top: r.top - crect.top,
      bottom: r.bottom - crect.top,
      cx: (r.left + r.right) / 2 - crect.left,
      cy: (r.top + r.bottom) / 2 - crect.top
    };
  }

  function addPath(d, dashed=false) {
    const p = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    p.setAttribute('d', d);
    p.setAttribute('fill', 'none');
    p.setAttribute('stroke', '#111827');
    p.setAttribute('stroke-width', '1.8');
    p.setAttribute('stroke-linejoin', 'miter');
    p.setAttribute('marker-end', 'url(#arrow)');
    if (dashed) p.setAttribute('stroke-dasharray', '6 4');
    svg.appendChild(p);
  }

  function placePill(text, x, y) {
    const d = document.createElement('div');
    d.className = 'edge-pill';
    d.innerHTML = text;
    canvas.appendChild(d);
    const pr = d.getBoundingClientRect();
    d.style.left = (x - pr.width / 2) + 'px';
    d.style.top = (y - pr.height / 2) + 'px';
  }

  for (const edge of window.EDGES || []) {
    const a = box(edge.from);
    const b = box(edge.to);
    const pyOff = edge.pillOffsetY || 0;
    if (edge.type === 'vstep') {
      const y1 = a.bottom;
      const y2 = b.top - 1;
      const my = edge.my !== undefined ? edge.my : (y1 + y2) / 2;
      addPath(`M ${a.cx} ${y1} L ${a.cx} ${my} L ${b.cx} ${my} L ${b.cx} ${y2}`, edge.dashed);
      if (edge.label) placePill(edge.label, (a.cx + b.cx) / 2, my + pyOff);
    } else if (edge.type === 'h') {
      const x1 = a.right;
      const x2 = b.left - 1;
      const y = (a.cy + b.cy) / 2;
      addPath(`M ${x1} ${y} L ${x2} ${y}`, edge.dashed);
      if (edge.label) placePill(edge.label, (x1 + x2) / 2, y + pyOff);
    } else if (edge.type === 'hrev') {
      const x1 = a.left;
      const x2 = b.right + 1;
      const y = (a.cy + b.cy) / 2;
      addPath(`M ${x1} ${y} L ${x2} ${y}`, edge.dashed);
      if (edge.label) placePill(edge.label, (x1 + x2) / 2, y + pyOff);
    } else if (edge.type === 'custom') {
      addPath(edge.path(a, b, crect), edge.dashed);
      if (edge.label && edge.pillPos) {
        const [px, py] = edge.pillPos(a, b, crect);
        placePill(edge.label, px, py + pyOff);
      }
    }
  }
}
window.addEventListener('DOMContentLoaded', drawConnectors);
</script>
"""


def _render_html_to_png(html_body: str, out_path: Path, width: int = 1280, height: int = 1200, pad: int = 24):
    browser = _find_browser()
    full_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>{BASE_CSS}</style>
</head>
<body>
{html_body}
<svg id="connectors" class="connectors">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.3 L 9.5 5 L 0 8.7 z" fill="#111827" />
    </marker>
  </defs>
</svg>
{CONNECTOR_JS}
</body>
</html>"""

    tmp_dir = Path(tempfile.gettempdir())
    html_file = tmp_dir / f"{out_path.stem}_render.html"
    raw_png = tmp_dir / f"{out_path.stem}_raw.png"
    html_file.write_text(full_html, encoding="utf-8")

    try:
        subprocess.run(
            [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=3",
                f"--window-size={width},{height}",
                f"--screenshot={raw_png}",
                html_file.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with Image.open(raw_png) as im:
            rgb = im.convert("RGB")
            bg = Image.new("RGB", rgb.size, (255, 255, 255))
            diff = ImageChops.difference(rgb, bg)
            bbox = diff.getbbox()
            if bbox:
                l, t, r, b = bbox
                l = max(0, l - pad)
                t = max(0, t - pad)
                r = min(rgb.width, r + pad)
                b = min(rgb.height, b + pad)
                rgb = rgb.crop((l, t, r, b))
            rgb.save(out_path, dpi=(300, 300))
        print(f"Saved {out_path} ({rgb.size[0]}x{rgb.size[1]})")
    finally:
        html_file.unlink(missing_ok=True)
        raw_png.unlink(missing_ok=True)


def generate_flowchart_dataset_training():
    """Clean 3-phase dataset & dual-training flowchart matching reference style."""
    html_body = f"""
<div id="canvas" class="canvas" style="width: 1000px; padding: 10px;">
  <div class="chart-title">Alur Dataset &amp; Pelatihan Model</div>

  <!-- PHASE 1 -->
  <div class="group-box" style="margin-bottom: 36px;">
    <div class="group-tag">1 · Persiapan &amp; Split Dataset</div>
    <div style="display:flex; justify-content:center; margin-bottom: 38px;">
      <div id="base_ds" class="card" style="width: 440px;">
        <div class="card-hdr">{ICONS['database']}<span>Base Dataset</span></div>
        <div class="card-body center-text">
          <b>200 Pesan Mentah</b> (100 Induk + 100 Susulan)<br />
          Split Awal <b>80% : 20%</b> sebelum augmentasi (160 Train / 40 Val)
        </div>
      </div>
    </div>

    <div style="display:grid; grid-template-columns: 1fr 1fr; gap: 40px;">
      <div id="ner_prep" class="card">
        <div class="card-hdr">{ICONS['tag']}<span>Named Entity Recognition</span></div>
        <div class="card-body">
          <ol>
            <li>Isolasi partisi train &amp; val (0% overlap)</li>
            <li>Augmentasi Regex &rarr; <b>800 Train / 200 Val</b></li>
            <li>Pelabelan otomatis BIO (20 tag)</li>
          </ol>
        </div>
      </div>
      <div id="spc_prep" class="card">
        <div class="card-hdr">{ICONS['link']}<span>Sequence Pair Classification</span></div>
        <div class="card-body">
          <ol>
            <li>Bentuk pasangan pesan di dalam tiap partisi</li>
            <li>Hard-Negative Mining &rarr; <b>11.875 Train / 2.955 Val</b></li>
            <li>Label biner: <b>MATCH</b> vs <b>NO_MATCH</b></li>
          </ol>
        </div>
      </div>
    </div>
  </div>

  <!-- PHASE 2 -->
  <div class="group-box" style="margin-bottom: 36px;">
    <div class="group-tag">2 · Pelatihan Model (Fine-Tuning)</div>
    <div style="display:grid; grid-template-columns: 1fr 1fr; gap: 40px;">
      <div id="ner_train" class="card">
        <div class="card-hdr">{ICONS['cpu']}<span>IndoBERT-Base-Uncased</span></div>
        <div class="card-body">
          <ol>
            <li><b>5 Epoch</b>, Batch 8, AdamW LR 2e-5</li>
            <li>Token Classification &amp; monitoring loss</li>
          </ol>
        </div>
      </div>
      <div id="spc_train" class="card">
        <div class="card-hdr">{ICONS['cpu']}<span>IndoBERT-Base-p2</span></div>
        <div class="card-body">
          <ol>
            <li><b>4 Epoch</b>, Batch 8, AdamW LR 2e-5</li>
            <li>Sequence Pair Classification &amp; monitoring loss</li>
          </ol>
        </div>
      </div>
    </div>
  </div>

  <!-- PHASE 3 -->
  <div class="group-box">
    <div class="group-tag">3 · Evaluasi &amp; Ekspor Model</div>
    <div style="display:flex; justify-content:center;">
      <div id="eval_box" class="card" style="width: 640px;">
        <div class="card-hdr">{ICONS['check']}<span>Evaluasi &amp; Seleksi Checkpoint Terbaik</span></div>
        <div class="card-body">
          <ol>
            <li>Hitung Accuracy, Precision, Recall, F1-Score, &amp; Confusion Matrix</li>
            <li>Pilih checkpoint terbaik: <b>NER Step 500 (F1 99.88%)</b> &amp; <b>SPC Step 4455 (F1 99.95%)</b></li>
            <li>Simpan bobot model, tokenizer, dan konfigurasi akhir</li>
          </ol>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
window.EDGES = [
  {{ from: 'base_ds', to: 'ner_prep', type: 'vstep' }},
  {{ from: 'base_ds', to: 'spc_prep', type: 'vstep' }},
  {{ from: 'ner_prep', to: 'ner_train', type: 'vstep' }},
  {{ from: 'spc_prep', to: 'spc_train', type: 'vstep' }},
  {{ from: 'ner_train', to: 'eval_box', type: 'vstep' }},
  {{ from: 'spc_train', to: 'eval_box', type: 'vstep' }},
];
</script>
"""
    _render_html_to_png(html_body, GAMBAR_DIR / "flowchart_dataset_training.png", width=1120, height=1060)


def generate_flowchart_end_to_end():
    """Simple, clear, non-jargon opening flowchart with wide clean orthogonal arrows."""
    html_body = f"""
<div id="canvas" class="canvas" style="width: 1180px; padding: 10px 10px 54px 10px;">
  <div class="chart-title">Alur Kerja Sistem Dual IndoBERT</div>

  <!-- STAGE 1 -->
  <div class="group-box" style="margin-bottom: 52px;">
    <div class="group-tag">Tahap 1 · Ekstraksi Pesan Baru</div>
    <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap: 56px;">
      <div id="s1_in" class="card">
        <div class="card-hdr">{ICONS['chat']}<span>1. Input Chat</span></div>
        <div class="card-body center-text">
          Pesan order WhatsApp<br />mentah &amp; format bebas
        </div>
      </div>
      <div id="s1_pre" class="card">
        <div class="card-hdr">{ICONS['filter']}<span>2. Bersihkan Teks</span></div>
        <div class="card-body center-text">
          Pecah per pesanan<br />&amp; rapikan format teks
        </div>
      </div>
      <div id="s1_ner" class="card">
        <div class="card-hdr">{ICONS['cpu']}<span>3. Model 1 (NER)</span></div>
        <div class="card-body center-text">
          Ekstrak info order<br />(driver, truk, rute, dll.)
        </div>
      </div>
      <div id="s1_post" class="card">
        <div class="card-hdr">{ICONS['table']}<span>4. Susun Tabel</span></div>
        <div class="card-body center-text">
          Buat baris order &amp;<br />tandai slot kosong
        </div>
      </div>
    </div>
  </div>

  <!-- STAGE 2 -->
  <div class="group-box">
    <div class="group-tag">Tahap 2 · Rekonsiliasi &amp; Output</div>
    <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap: 56px;">
      <div id="s2_out" class="card">
        <div class="card-hdr">{ICONS['database']}<span>7. Simpan &amp; Ekspor</span></div>
        <div class="card-body center-text">
          Tampilkan di tabel UI<br />&amp; ekspor ke Excel
        </div>
      </div>
      <div id="s2_gate" class="card">
        <div class="card-hdr">{ICONS['shield']}<span>6. Validasi Aturan</span></div>
        <div class="card-body center-text">
          Cek tanggal, kuota,<br />&amp; cegah duplikat driver
        </div>
      </div>
      <div id="s2_spc" class="card">
        <div class="card-hdr">{ICONS['link']}<span>5. Model 2 (SPC)</span></div>
        <div class="card-body center-text">
          Cocokkan susulan<br />dengan order induk
        </div>
      </div>
      <div id="s2_route" class="card">
        <div class="card-hdr decision">{ICONS['branch']}<span>Ada Order Lama?</span></div>
        <div class="card-body center-text">
          Cek order di database<br />yang masih kosong
        </div>
      </div>
    </div>
  </div>
</div>

<script>
window.EDGES = [
  {{ from: 's1_in', to: 's1_pre', type: 'h' }},
  {{ from: 's1_pre', to: 's1_ner', type: 'h' }},
  {{ from: 's1_ner', to: 's1_post', type: 'h' }},
  {{ from: 's1_post', to: 's2_route', type: 'vstep' }},
  {{ from: 's2_route', to: 's2_spc', type: 'hrev', pillOffsetY: -22, label: 'Ya' }},
  {{ from: 's2_spc', to: 's2_gate', type: 'hrev' }},
  {{ from: 's2_gate', to: 's2_out', type: 'hrev' }},
  {{
    from: 's2_route',
    to: 's2_out',
    type: 'custom',
    dashed: true,
    label: 'Tidak ada -> Simpan sebagai Order Baru',
    path: (a, b, crect) => {{
      const yBot = a.bottom + 54;
      return `M ${{a.cx}} ${{a.bottom}} L ${{a.cx}} ${{yBot}} L ${{b.cx}} ${{yBot}} L ${{b.cx}} ${{b.bottom + 1}}`;
    }},
    pillPos: (a, b, crect) => [(a.cx + b.cx) / 2, a.bottom + 54]
  }}
];
</script>
"""
    _render_html_to_png(html_body, GAMBAR_DIR / "flowchart_end_to_end.png", width=1240, height=760)


def generate_demo_stage1_ner():
    """Visual proof of Model 1 (IndoBERT NER) with short title and zero subtitle."""
    ner_path = ROOT_DIR / "tmp/analytics_state/latest_ner_eval.json"
    if not ner_path.exists():
        return
    ner_data = json.loads(ner_path.read_text(encoding="utf-8-sig"))
    recs_c1 = [r for r in ner_data["records"] if r.get("_chunk") == 1]
    recs_c2 = [r for r in ner_data["records"] if r.get("_chunk") == 2]
    recs = recs_c1 + recs_c2

    raw_paste = html.escape(recs_c1[0]["_source"].strip() + "\n\n" + recs_c2[0]["_source"].strip())

    rows_html = []
    for r in recs:
        drv = str(r.get("Driver", "") or "")
        is_filled = bool(drv)
        badge = '<span style="background:#E2E8F0;color:#0F172A;padding:2px 6px;border-radius:3px;font-weight:700;font-size:10.5px;">TERISI</span>' if is_filled else '<span style="background:#FEF3C7;color:#92400E;padding:2px 6px;border-radius:3px;font-weight:700;font-size:10.5px;">KOSONG</span>'
        row_bg = "#FFFFFF" if is_filled else "#FFFDF5"
        cells = [
            str(r.get("No.", "")),
            str(r.get("Tgl RO", "") or "-"),
            str(r.get("Tgl Muat", "") or "-"),
            str(r.get("Pickup", "") or "-"),
            str(r.get("Tujuan", "") or "-"),
            str(r.get("No. Plat", "") or "-"),
            str(r.get("Type Truck", "") or "-"),
            drv or "-",
            str(r.get("Kontak Driver", "") or "-"),
        ]
        tds = "".join(f'<td style="padding:5px 7px;border:1px solid #CBD5E1;text-align:center;">{html.escape(c)}</td>' for c in cells)
        tds += f'<td style="padding:5px 7px;border:1px solid #CBD5E1;text-align:center;">{badge}</td>'
        rows_html.append(f'<tr style="background:{row_bg};">{tds}</tr>')

    html_body = f"""
<div id="canvas" class="canvas" style="width: 1300px; padding: 10px;">
  <div class="chart-title">Stage 1: Ekstraksi Data Order (Model 1 NER)</div>

  <div style="display:grid; grid-template-columns: 350px 1fr; gap: 195px; align-items: stretch;">
    <div id="raw_in" class="card">
      <div class="card-hdr left">{ICONS['chat']}<span>1. Input Mentah Di-Paste</span></div>
      <div class="card-body" style="padding: 12px 14px;">
        <pre style="font-family: Consolas, monospace; font-size: 11.4px; line-height: 1.44; color: #0F172A; white-space: pre-wrap;">{raw_paste}</pre>
      </div>
    </div>

    <div id="ner_out" class="card">
      <div class="card-hdr left">{ICONS['table']}<span>2. Hasil Tabel Terstruktur (12 Baris)</span></div>
      <div class="card-body" style="padding: 12px 14px;">
        <table style="width:100%; border-collapse:collapse; font-size:11.6px;">
          <thead>
            <tr style="background:#16365D; color:#ffffff;">
              <th style="padding:6px 5px;border:1px solid #16365D;">No</th>
              <th style="padding:6px 6px;border:1px solid #16365D;">Tgl RO</th>
              <th style="padding:6px 6px;border:1px solid #16365D;">Muat</th>
              <th style="padding:6px 6px;border:1px solid #16365D;">Pickup</th>
              <th style="padding:6px 6px;border:1px solid #16365D;">Tujuan</th>
              <th style="padding:6px 6px;border:1px solid #16365D;">No. Plat</th>
              <th style="padding:6px 5px;border:1px solid #16365D;">Truk</th>
              <th style="padding:6px 6px;border:1px solid #16365D;">Driver</th>
              <th style="padding:6px 6px;border:1px solid #16365D;">Kontak</th>
              <th style="padding:6px 6px;border:1px solid #16365D;">Status</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows_html)}
          </tbody>
        </table>
        <div style="margin-top:10px; font-size:12px; color:#334155; display:flex; align-items:center; gap:7px;">
          {ICONS['check']}
          <span>Kuota <b>5 UNIT</b> &amp; <b>7 UNIT</b> diekspansi otomatis; baris kosong menunggu pesan susulan di Stage 2.</span>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
window.EDGES = [
  {{ from: 'raw_in', to: 'ner_out', type: 'h', pillOffsetY: -34, label: 'Model 1: IndoBERT NER<br/><span style="font-weight:400;color:#475569">(24.4 ms &amp; 17.5 ms)</span>' }}
];
</script>
"""
    _render_html_to_png(html_body, GAMBAR_DIR / "demo_stage1_ner_extraction.png", width=1360, height=880)


def generate_demo_stage2_spc():
    """Visual proof of Model 2 (IndoBERT SPC) with short title and zero subtitle."""
    s2_path = ROOT_DIR / "tmp/analytics_state/latest_stage2_match.json"
    if not s2_path.exists():
        return
    s2_data = json.loads(s2_path.read_text(encoding="utf-8-sig"))
    rec = [x for x in s2_data["rows"] if x.get("predicted_label") == "MATCH"][0]

    p_match = float(rec["p_match"])
    cand_rows = rec["candidate_source_rows"]
    after_rows = rec["after_rows"]
    inc_lines = str(rec["incoming_text"]).strip().splitlines()
    split_idx = next((i for i, ln in enumerate(inc_lines) if "16:00" in ln), len(inc_lines) // 2)
    col1 = html.escape("\n".join(inc_lines[:split_idx]))
    col2 = html.escape("(lanjutan blok pesan...)\n\n" + "\n".join(inc_lines[split_idx:]))

    def make_rows(items, is_after=False):
        out = []
        for r in items:
            st = str(r.get("Status", ""))
            if is_after and st == "BARU":
                badge = '<span style="background:#DCFCE7;color:#166534;padding:2px 7px;border-radius:3px;font-weight:700;font-size:10.5px;">BARU (MERGE)</span>'
                bg = "#F0FDF4"
            elif "KOSONG" in st:
                badge = '<span style="background:#FEF3C7;color:#92400E;padding:2px 7px;border-radius:3px;font-weight:700;font-size:10.5px;">KOSONG</span>'
                bg = "#FFFDF5"
            else:
                badge = '<span style="background:#E2E8F0;color:#0F172A;padding:2px 7px;border-radius:3px;font-weight:700;font-size:10.5px;">TERISI</span>'
                bg = "#FFFFFF"
            vals = [
                str(r.get("No.", "")),
                str(r.get("Tgl RO", "") or "-"),
                str(r.get("Tgl Muat", "") or "-"),
                str(r.get("Pickup", "") or "-"),
                str(r.get("Tujuan", "") or "-"),
                str(r.get("No. Plat", "") or "-"),
                str(r.get("Driver", "") or "-"),
            ]
            tds = "".join(f'<td style="padding:5px 6px;border:1px solid #CBD5E1;text-align:center;">{html.escape(v)}</td>' for v in vals)
            tds += f'<td style="padding:5px 6px;border:1px solid #CBD5E1;text-align:center;">{badge}</td>'
            out.append(f'<tr style="background:{bg};">{tds}</tr>')
        return "".join(out)

    before_html = make_rows(cand_rows, is_after=False)
    after_html = make_rows(after_rows, is_after=True)
    tbl_hdr = """
      <tr style="background:#16365D;color:#ffffff;">
        <th style="padding:6px 5px;border:1px solid #16365D;">No</th>
        <th style="padding:6px 5px;border:1px solid #16365D;">Tgl RO</th>
        <th style="padding:6px 5px;border:1px solid #16365D;">Muat</th>
        <th style="padding:6px 5px;border:1px solid #16365D;">Pickup</th>
        <th style="padding:6px 5px;border:1px solid #16365D;">Tujuan</th>
        <th style="padding:6px 5px;border:1px solid #16365D;">No. Plat</th>
        <th style="padding:6px 5px;border:1px solid #16365D;">Driver</th>
        <th style="padding:6px 6px;border:1px solid #16365D;">Status</th>
      </tr>
    """

    html_body = f"""
<div id="canvas" class="canvas" style="width: 1250px; padding: 10px;">
  <div class="chart-title">Stage 2: Rekonsiliasi Pesan Susulan (Model 2 SPC)</div>

  <div style="display:grid; grid-template-columns: 540px 1fr; gap: 160px; align-items: center;">
    <div id="left_stack" style="display:flex; flex-direction:column; gap:16px;">
      <div class="card">
        <div class="card-hdr left">{ICONS['database']}<span>1A. Order Induk Terbuka (Before: 1/5 Terisi)</span></div>
        <div class="card-body" style="padding: 10px 12px;">
          <table style="width:100%;border-collapse:collapse;font-size:11.2px;">
            <thead>{tbl_hdr}</thead>
            <tbody>{before_html}</tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-hdr left slate">{ICONS['chat']}<span>1B. Pesan Susulan Masuk (Full Text)</span></div>
        <div class="card-body" style="padding: 10px 14px; display:grid; grid-template-columns: 1fr 1fr; gap: 14px;">
          <pre style="font-family:Consolas,monospace;font-size:10.9px;line-height:1.38;color:#0F172A;white-space:pre-wrap;">{col1}</pre>
          <pre style="font-family:Consolas,monospace;font-size:10.9px;line-height:1.38;color:#0F172A;white-space:pre-wrap;border-left:1px dashed #CBD5E1;padding-left:12px;">{col2}</pre>
        </div>
      </div>
    </div>

    <div id="right_after" class="card">
      <div class="card-hdr left">{ICONS['merge']}<span>2. Hasil Rekonsiliasi (After: 5/5 Lengkap)</span></div>
      <div class="card-body" style="padding: 14px;">
        <table style="width:100%;border-collapse:collapse;font-size:11.6px;">
          <thead>{tbl_hdr}</thead>
          <tbody>{after_html}</tbody>
        </table>
        <div style="margin-top:14px; padding:10px 12px; border:1.2px solid #16365D; border-radius:6px; background:#F8FAFC; font-size:12.2px; line-height:1.5;">
          <div style="display:flex;align-items:center;gap:6px;font-weight:700;color:#16365D;margin-bottom:4px;">
            {ICONS['shield']}<span>AUTO_MERGE_DITERAPKAN</span>
          </div>
          Baris #1 (<b>Rifai</b>) dipertahankan sebagai induk (1 duplikat disaring); baris #2–#5 (<b>Deni, Arif, Parto, Heri</b>) mengisi 4 slot kosong.
        </div>
      </div>
    </div>
  </div>
</div>

<script>
window.EDGES = [
  {{
    from: 'left_stack',
    to: 'right_after',
    type: 'h',
    pillOffsetY: -30,
    label: 'Model 2 SPC:<br/>MATCH ({p_match*100:.2f}%)'
  }}
];
</script>
"""
    _render_html_to_png(html_body, GAMBAR_DIR / "demo_stage2_spc_reconciliation.png", width=1340, height=940)


def _style_academic_ax(ax, title: str, xlabel: str, ylabel: str):
    ax.set_facecolor("#FFFFFF")
    for spine in ax.spines.values():
        spine.set_edgecolor("#111827")
        spine.set_linewidth(1.2)
    ax.tick_params(
        direction="in", length=5, width=1.1, colors="#111827",
        bottom=True, top=True, left=True, right=True, which="major", labelsize=10,
    )
    ax.tick_params(
        direction="in", length=2.8, width=0.8, colors="#111827",
        bottom=True, top=True, left=True, right=True, which="minor",
    )
    ax.grid(which="major", linestyle=":", alpha=0.6, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10, color="#111827")
    ax.set_xlabel(xlabel, fontsize=10.5, fontweight="bold", color="#111827")
    ax.set_ylabel(ylabel, fontsize=10.5, fontweight="bold", color="#111827")


def generate_dataset_distributions():
    """Scopus/IEEE style empirical NER entity & SPC pair distributions with concise titles."""
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Georgia", "DejaVu Serif"]

    ner_train = json.loads((ROOT_DIR / "dataset_train/split/NER/ner_train.json").read_text(encoding="utf-8"))
    ner_val = json.loads((ROOT_DIR / "dataset_train/split/NER/ner_val.json").read_text(encoding="utf-8"))
    spc_train = json.loads((ROOT_DIR / "dataset_train/split/SPC/spc_train_proper.json").read_text(encoding="utf-8"))
    spc_val = json.loads((ROOT_DIR / "dataset_train/split/SPC/spc_val_proper.json").read_text(encoding="utf-8"))

    c_train = Counter(t[2:] for row in ner_train for t in row["ner_tags"] if t.startswith("B-"))
    c_val = Counter(t[2:] for row in ner_val for t in row["ner_tags"] if t.startswith("B-"))
    entities = sorted(c_train.keys(), key=lambda k: c_train[k])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    fig.patch.set_facecolor("white")

    y = np.arange(len(entities))
    h = 0.37
    tr_vals = [c_train[e] for e in entities]
    va_vals = [c_val[e] for e in entities]

    ax1.barh(y + h / 2, tr_vals, height=h, color="#16365D", edgecolor="#111827", linewidth=0.8, label=f"Train ({len(ner_train)})")
    ax1.barh(y - h / 2, va_vals, height=h, color="#E2E8F0", edgecolor="#111827", linewidth=0.8, hatch="///", label=f"Val ({len(ner_val)})")
    _style_academic_ax(ax1, "Distribusi Entitas NER", "Jumlah Span (B-*)", "")
    ax1.set_yticks(y)
    ax1.set_yticklabels(entities, fontsize=9.2, fontweight="bold")
    ax1.set_xlim(0, max(tr_vals) * 1.18)
    leg1 = ax1.legend(loc="lower right", frameon=True, fontsize=9.2, facecolor="white", framealpha=1)
    leg1.get_frame().set_edgecolor("#111827")

    for idx, (tv, vv) in enumerate(zip(tr_vals, va_vals)):
        ax1.text(tv + 45, idx + h / 2, f"{tv:,}", va="center", fontsize=8.5, fontweight="bold", color="#16365D")
        ax1.text(vv + 45, idx - h / 2, f"{vv:,}", va="center", fontsize=8.5, color="#334155")

    kinds = ["positive_original", "positive_synthetic", "negative_hard", "negative_random"]
    kind_labels = ["Pos Original\n(MATCH)", "Pos Synthetic\n(MATCH)", "Hard Negative\n(NO_MATCH)", "Random Neg\n(NO_MATCH)"]
    sc_train = Counter(x["pair_kind"] for x in spc_train)
    sc_val = Counter(x["pair_kind"] for x in spc_val)

    x = np.arange(len(kinds))
    w = 0.36
    s_tr = [sc_train[k] for k in kinds]
    s_va = [sc_val[k] for k in kinds]

    b1 = ax2.bar(x - w / 2, s_tr, width=w, color="#16365D", edgecolor="#111827", linewidth=0.8, label=f"Train ({len(spc_train):,})")
    b2 = ax2.bar(x + w / 2, s_va, width=w, color="#E2E8F0", edgecolor="#111827", linewidth=0.8, hatch="///", label=f"Val ({len(spc_val):,})")
    _style_academic_ax(ax2, "Komposisi Pasangan SPC", "", "Jumlah Pasangan")
    ax2.set_xticks(x)
    ax2.set_xticklabels(kind_labels, fontsize=9, fontweight="bold")
    ax2.set_ylim(0, max(s_tr) * 1.18)
    leg2 = ax2.legend(loc="upper left", frameon=True, fontsize=9.2, facecolor="white", framealpha=1)
    leg2.get_frame().set_edgecolor("#111827")

    for bar in list(b1) + list(b2):
        val = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val + 80, f"{val:,}",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#111827",
        )

    plt.tight_layout()
    out_path = GAMBAR_DIR / "dataset_distributions.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def _extract_series(trainer_state_path: Path):
    ts = json.loads(trainer_state_path.read_text(encoding="utf-8"))
    hist = ts["log_history"]
    tr_ep = [x["epoch"] for x in hist if "loss" in x]
    tr_loss = [x["loss"] for x in hist if "loss" in x]
    evals = [x for x in hist if "eval_loss" in x]
    ev_ep = [x["epoch"] for x in evals]
    ev_loss = [x["eval_loss"] for x in evals]
    ev_f1 = [x.get("eval_f1", x.get("eval_f1_match")) for x in evals]
    return ts, tr_ep, tr_loss, ev_ep, ev_loss, ev_f1


def generate_training_loss_and_checkpoints():
    """Scopus/IEEE style actual train/val loss curves and checkpoint F1 scores with concise titles."""
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Georgia", "DejaVu Serif"]

    ner_200 = _extract_series(ROOT_DIR / "models/indobert_NER_200/checkpoint-100/trainer_state.json")
    ner_prop = _extract_series(ROOT_DIR / "models/indobert_NER_proper_split/checkpoint-500/trainer_state.json")
    spc_15k = _extract_series(ROOT_DIR / "models/indobenchmark/indobert-base-p2_15k/checkpoint-7500/trainer_state.json")
    spc_prop = _extract_series(ROOT_DIR / "models/indobert_spc_proper_split/checkpoint-5940/trainer_state.json")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.4))
    fig.patch.set_facecolor("white")

    # Loss NER
    ax = axes[0, 0]
    ax.plot(ner_200[1], ner_200[2], color="#B91C1C", linestyle=":", lw=1.6, label="NER 200 Train")
    ax.plot(ner_200[3], ner_200[4], color="#B91C1C", marker="o", lw=2.0, label="NER 200 Val (0.0445)")
    ax.plot(ner_prop[1], ner_prop[2], color="#5B84B1", linestyle="--", lw=1.5, label="NER Proper Train")
    ax.plot(ner_prop[3], ner_prop[4], color="#16365D", marker="s", lw=2.2, label="NER Proper Val (0.0012)")
    _style_academic_ax(ax, "Loss Model NER", "Epoch", "Loss")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    leg = ax.legend(fontsize=8.6, frameon=True, loc="upper right", facecolor="white", framealpha=1)
    leg.get_frame().set_edgecolor("#111827")

    # Loss SPC
    ax = axes[0, 1]
    win = 15
    spc_prop_sm = np.convolve(spc_prop[2], np.ones(win) / win, mode="valid")
    spc_prop_ep = spc_prop[1][win - 1 :]
    spc_15k_sm = np.convolve(spc_15k[2], np.ones(win) / win, mode="valid")
    spc_15k_ep = spc_15k[1][win - 1 :]

    ax.plot(spc_15k_ep, spc_15k_sm, color="#B91C1C", linestyle=":", lw=1.5, label="SPC 15k Train")
    ax.plot(spc_15k[3], spc_15k[4], color="#B91C1C", marker="o", lw=2.0, label="SPC 15k Val (0.401)")
    ax.plot(spc_prop_ep, spc_prop_sm, color="#5B84B1", linestyle="--", lw=1.5, label="SPC Proper Train")
    ax.plot(spc_prop[3], spc_prop[4], color="#16365D", marker="s", lw=2.2, label="SPC Proper Val (0.0032)")
    _style_academic_ax(ax, "Loss Model SPC", "Epoch", "Loss")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    leg = ax.legend(fontsize=8.6, frameon=True, loc="upper right", facecolor="white", framealpha=1)
    leg.get_frame().set_edgecolor("#111827")

    # F1 NER
    ax = axes[1, 0]
    f1_200 = [v * 100 for v in ner_200[5]]
    f1_prop = [v * 100 for v in ner_prop[5]]
    ax.plot(ner_200[3], f1_200, color="#B91C1C", marker="o", lw=2.0, label="NER 200 (97.81%)")
    ax.plot(ner_prop[3], f1_prop, color="#16365D", marker="s", lw=2.2, label="NER Proper (99.88%)")
    best_ep, best_val = ner_prop[3][-1], f1_prop[-1]
    ax.scatter([best_ep], [best_val], s=190, color="#D97706", edgecolor="#111827", linewidth=0.8, marker="*", zorder=6, label="Best: Step 500")
    ax.annotate(
        f"Best: {best_val:.2f}%\n(Step 500)",
        xy=(best_ep, best_val), xytext=(best_ep - 1.15, best_val - 12),
        fontsize=8.8, fontweight="bold", color="#111827",
        arrowprops=dict(arrowstyle="->", color="#111827", lw=1.2),
        bbox=dict(boxstyle="square,pad=0.3", fc="#FFFBEB", ec="#111827", lw=0.9),
    )
    _style_academic_ax(ax, "F1-Score Validasi NER", "Epoch", "F1-Score (%)")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylim(40, 104)
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    leg = ax.legend(fontsize=8.6, frameon=True, loc="lower right", facecolor="white", framealpha=1)
    leg.get_frame().set_edgecolor("#111827")

    # F1 SPC
    ax = axes[1, 1]
    sf1_15k = [v * 100 for v in spc_15k[5]]
    sf1_prop = [v * 100 for v in spc_prop[5]]
    ax.plot(spc_15k[3], sf1_15k, color="#B91C1C", marker="o", lw=2.0, label="SPC 15k (91.58%)")
    ax.plot(spc_prop[3], sf1_prop, color="#16365D", marker="s", lw=2.2, label="SPC Proper (99.95%)")
    best_idx = int(np.argmax(sf1_prop))
    s_best_ep, s_best_val = spc_prop[3][best_idx], sf1_prop[best_idx]
    ax.scatter([s_best_ep], [s_best_val], s=190, color="#D97706", edgecolor="#111827", linewidth=0.8, marker="*", zorder=6, label="Best: Step 4455")
    ax.annotate(
        f"Best: {s_best_val:.2f}%\n(Step 4455)",
        xy=(s_best_ep, s_best_val), xytext=(s_best_ep - 0.95, s_best_val - 7.5),
        fontsize=8.8, fontweight="bold", color="#111827",
        arrowprops=dict(arrowstyle="->", color="#111827", lw=1.2),
        bbox=dict(boxstyle="square,pad=0.3", fc="#FFFBEB", ec="#111827", lw=0.9),
    )
    _style_academic_ax(ax, "F1-Match Validasi SPC", "Epoch", "F1-Match (%)")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylim(75, 103)
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    leg = ax.legend(fontsize=8.6, frameon=True, loc="lower right", facecolor="white", framealpha=1)
    leg.get_frame().set_edgecolor("#111827")

    plt.tight_layout()
    out_path = GAMBAR_DIR / "training_loss_and_checkpoints.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def extract_ui_preview():
    """Extract Streamlit UI & Excel preview figure (Gambar 13) from paper docx."""
    if not PAPER_DOCX.exists():
        return
    with zipfile.ZipFile(PAPER_DOCX) as z:
        data = z.read("word/media/image15.png")
    out_path = GAMBAR_DIR / "ui_streamlit_preview.png"
    out_path.write_bytes(data)
    print(f"Saved {out_path}")


def generate_dual_indobert_architecture():
    """Rebuild dual_indobert_architecture.png keeping its exact colors/generic layout while fixing all arrows."""
    def encoder_block(prefix: str, idx: int) -> str:
        return f"""
        <div id="{prefix}_blk{idx}" style="border-radius:6px; overflow:hidden; border:1px solid #334155;">
          <div style="background:#4A6B8A; color:#ffffff; font-size:10.5px; padding:4px 0; text-align:center;">Add &amp; Norm</div>
          <div style="background:#173B66; color:#ffffff; font-size:12px; font-weight:700; padding:8px 0; text-align:center;">Multi-Head Self-Attention</div>
          <div style="background:#4A6B8A; color:#ffffff; font-size:10.5px; padding:4px 0; text-align:center;">Add &amp; Norm</div>
          <div style="background:#387CC0; color:#ffffff; font-size:12px; font-weight:700; padding:8px 0; text-align:center;">Feed-Forward Network</div>
        </div>"""

    def col_html(prefix: str, subtitle: str, input_lbl: str, pool_lbl: str, pool_bg: str, pool_fg: str, out_lbl: str, out_note: str, mult_side: str) -> str:
        mult_pos = "left:-34px;" if mult_side == "left" else "right:-34px;"
        return f"""
      <div style="display:flex; flex-direction:column; align-items:center; width:340px;">
        <div style="font-family:Georgia,serif; font-size:14px; font-weight:700; color:#1E3A5F; margin-bottom:10px;">{subtitle}</div>

        <div id="{prefix}_in" style="width:100%; background:#E2E9F1; border:1.2px solid #94A3B8; border-radius:7px; padding:12px 0; text-align:center; font-size:12.5px; font-weight:700; color:#0F172A; margin-bottom:20px;">{input_lbl}</div>

        <div id="{prefix}_tok" style="width:100%; background:#B5C7DC; border:1.2px solid #7A94B3; border-radius:7px; padding:12px 0; text-align:center; font-size:12.5px; font-weight:700; color:#0F172A; margin-bottom:20px;">Tokenizer (WordPiece)</div>

        <div id="{prefix}_emb" style="width:100%; background:#2F5D8A; border-radius:7px; padding:12px 0; text-align:center; font-size:12.5px; font-weight:700; color:#ffffff; margin-bottom:22px;">Embedding Layer</div>

        <div id="{prefix}_enc" style="position:relative; width:100%; border:1.8px dashed #1E293B; border-radius:8px; padding:10px 16px 14px 16px; background:#ffffff; margin-bottom:22px;">
          <div style="text-align:center; font-family:Georgia,serif; font-size:13px; font-weight:700; color:#0F172A; margin-bottom:10px;">IndoBERT Encoder</div>
          <div style="position:absolute; top:50%; {mult_pos} transform:translateY(-50%) rotate(-90deg); font-size:15px; font-weight:700; color:#0F172A;">&times;12</div>
          {encoder_block(prefix, 1)}
          <div style="height:16px;"></div>
          {encoder_block(prefix, 2)}
        </div>

        <div id="{prefix}_pool" style="width:100%; background:{pool_bg}; border-radius:7px; padding:12px 0; text-align:center; font-size:12.5px; font-weight:700; color:{pool_fg}; margin-bottom:20px;">{pool_lbl}</div>

        <div id="{prefix}_lin" style="width:100%; background:#162544; border-radius:7px; padding:12px 0; text-align:center; font-size:12.5px; font-weight:700; color:#ffffff; margin-bottom:20px;">Linear Layer</div>

        <div id="{prefix}_soft" style="width:100%; background:#58875B; border-radius:7px; padding:12px 0; text-align:center; font-size:12.5px; font-weight:700; color:#ffffff; margin-bottom:20px;">Softmax</div>

        <div id="{prefix}_out" style="width:100%; background:#162544; border-radius:7px; padding:12px 0; text-align:center; font-size:12.5px; font-weight:700; color:#ffffff;">{out_lbl}</div>

        <div style="font-size:11px; font-style:italic; color:#475569; margin-top:6px;">{out_note}</div>
      </div>"""

    left_col = col_html("ner", "Named Entity Recognition", "Input Text", "All Token Hidden States", "#4A6B8A", "#ffffff", "Entity Labels", "per token", "left")
    right_col = col_html("spc", "Sentence Pair Classification", "Input Sentence Pair", "[CLS] Representation", "#CE9B43", "#0F172A", "MATCH / NO_MATCH", "per sequence", "right")

    html_body = f"""
<div id="canvas" class="canvas" style="width: 880px; padding: 14px 40px;">
  <div style="text-align:center; font-family:Georgia,serif; font-size:20px; font-weight:700; color:#0F172A; margin-bottom:18px;">
    Dual IndoBERT Architecture
  </div>

  <div style="display:flex; justify-content:space-between; align-items:flex-start; position:relative;">
    {left_col}
    <div style="position:absolute; left:50%; top:0; bottom:10px; border-left:1px dotted #CBD5E1;"></div>
    {right_col}
  </div>

  <div style="text-align:center; font-size:11.5px; font-style:italic; color:#64748B; margin-top:20px;">
    BERT-base &nbsp;&middot;&nbsp; 12 Layers &nbsp;&middot;&nbsp; 768 Hidden &nbsp;&middot;&nbsp; 12 Attention Heads
  </div>
</div>

<script>
window.EDGES = [
  {{ from: 'ner_in', to: 'ner_tok', type: 'vstep' }},
  {{ from: 'ner_tok', to: 'ner_emb', type: 'vstep' }},
  {{ from: 'ner_emb', to: 'ner_enc', type: 'vstep' }},
  {{ from: 'ner_blk1', to: 'ner_blk2', type: 'vstep' }},
  {{ from: 'ner_enc', to: 'ner_pool', type: 'vstep' }},
  {{ from: 'ner_pool', to: 'ner_lin', type: 'vstep' }},
  {{ from: 'ner_lin', to: 'ner_soft', type: 'vstep' }},
  {{ from: 'ner_soft', to: 'ner_out', type: 'vstep' }},

  {{ from: 'spc_in', to: 'spc_tok', type: 'vstep' }},
  {{ from: 'spc_tok', to: 'spc_emb', type: 'vstep' }},
  {{ from: 'spc_emb', to: 'spc_enc', type: 'vstep' }},
  {{ from: 'spc_blk1', to: 'spc_blk2', type: 'vstep' }},
  {{ from: 'spc_enc', to: 'spc_pool', type: 'vstep' }},
  {{ from: 'spc_pool', to: 'spc_lin', type: 'vstep' }},
  {{ from: 'spc_lin', to: 'spc_soft', type: 'vstep' }},
  {{ from: 'spc_soft', to: 'spc_out', type: 'vstep' }},
];
</script>
"""
    _render_html_to_png(html_body, GAMBAR_DIR / "dual_indobert_architecture.png", width=980, height=1200)


def main():
    GAMBAR_DIR.mkdir(parents=True, exist_ok=True)
    generate_dual_indobert_architecture()
    generate_flowchart_dataset_training()
    generate_flowchart_end_to_end()
    generate_demo_stage1_ner()
    generate_demo_stage2_spc()
    generate_dataset_distributions()
    generate_training_loss_and_checkpoints()
    extract_ui_preview()


if __name__ == "__main__":
    main()
