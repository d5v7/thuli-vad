"""Render the reported teacher-agreement diagnostic as a transparent SVG.

Inputs are the rounded values the user reported from the Kaggle diagnostic.
They are not human-ground-truth accuracy or estimates with independent frames.
"""
import csv
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
with (HERE / 'teacher_agreement.csv').open(newline='') as stream:
    rows = list(csv.DictReader(stream))
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="690" viewBox="0 0 1000 690">',
       '<rect width="1000" height="690" rx="20" fill="#f6faf7"/>',
       '<g font-family="system-ui, sans-serif" fill="#15382e">',
       '<text x="55" y="58" font-size="25" font-weight="700">Agreement with the training teacher</text>',
       '<text x="55" y="88" font-size="15" fill="#8b4f24">Diagnostic F1 vs Silero-generated labels — not human-verified accuracy</text>',
       '<text x="55" y="112" font-size="14" fill="#536f65">Threshold 0.5 · sampled frames, not independent recordings · English not tested</text>']
left, width, y0, gap = 200, 650, 153, 44
for tick in [0, .25, .5, .75, 1]:
    x = left + width * tick
    svg.append(f'<line x1="{x}" y1="{y0-12}" x2="{x}" y2="{y0+gap*10-8}" stroke="#d8e5dd"/>')
    svg.append(f'<text x="{x}" y="{y0+gap*10+20}" text-anchor="middle" font-size="13" fill="#536f65">{tick:.2f}</text>')
for i, row in enumerate(rows):
    y = y0 + i * gap
    value = float(row['f1_rounded'])
    svg.append(f'<text x="{left-16}" y="{y+17}" text-anchor="end" font-size="15">{escape(row["language"])}</text>')
    svg.append(f'<rect x="{left}" y="{y}" width="{width*value:.2f}" height="23" rx="4" fill="#2f8b72"/>')
    svg.append(f'<text x="{left+width+16}" y="{y+17}" font-size="14">{value:.3f}  (n={int(row["frames_sampled"])})</text>')
svg.extend(['<text x="55" y="656" font-size="13" fill="#536f65">Scores are rounded from a manually reported diagnostic; no independent accuracy is claimed.</text>', '</g></svg>'])
(HERE / 'teacher-agreement.svg').write_text('\n'.join(svg) + '\n')
