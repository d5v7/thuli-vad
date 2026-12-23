"""Create artifact-size and input-cadence figures; no quality claims are implied."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
font = 'font-family="system-ui, sans-serif"'

def save(name, lines):
    (HERE / f'{name}.svg').write_text('\n'.join(lines) + '\n')

s = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="410" viewBox="0 0 1000 410">',
     '<rect width="1000" height="410" rx="18" fill="#f6faf7"/>',
     f'<g {font} fill="#15382e">',
     '<text x="48" y="56" font-size="25" font-weight="700">ONNX model-file sizes</text>',
     '<text x="48" y="85" font-size="15" fill="#526d63">File size only · no claim about speed, quality or total deployment footprint</text>']
left, width, top = 220, 650, 135
for tick in [0, 500, 1000, 1500, 2000]:
    x=left+width*tick/2300
    s.append(f'<line x1="{x:.2f}" y1="{top-20}" x2="{x:.2f}" y2="{top+158}" stroke="#d8e5dd"/>')
    s.append(f'<text x="{x:.2f}" y="{top+185}" text-anchor="middle" font-size="13" fill="#536f65">{tick}</text>')
for label, value, y, color, result in [('Thuli pilot',29.271,145,'#2f8b72','29.271 kB'),('Silero VAD 6.2.3',2220,220,'#7f9f94','≈ 2,220 kB')]:
    s.append(f'<text x="{left-18}" y="{y+22}" text-anchor="end" font-size="16">{label}</text>')
    s.append(f'<rect x="{left}" y="{y}" width="{width*value/2300:.2f}" height="32" rx="4" fill="{color}"/>')
    s.append(f'<text x="{left+width*value/2300+12:.2f}" y="{y+22}" font-size="15" font-weight="700">{result}</text>')
s.extend(['<text x="545" y="348" text-anchor="middle" font-size="14" fill="#536f65">Model-file size in decimal kB (1 kB = 1,000 bytes)</text>',
          '<text x="48" y="380" font-size="13" fill="#536f65">Silero size is GitHub’s rounded display; runtime and preprocessing are excluded.</text>', '</g></svg>'])
save('model-size-comparison',s)

s = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="470" viewBox="0 0 1000 470">',
     '<rect width="1000" height="470" rx="18" fill="#f6faf7"/>',f'<g {font} fill="#15382e">',
     '<text x="48" y="56" font-size="25" font-weight="700">Example frame and hop durations</text>',
     '<text x="48" y="85" font-size="15" fill="#8b4f24">Input cadence is not measured detection latency or accuracy</text>']
left, width, top = 240, 650, 145
for tick in [0, 10, 20, 30, 40]:
    x=left+width*tick/40
    s.append(f'<line x1="{x:.2f}" y1="{top-25}" x2="{x:.2f}" y2="{top+210}" stroke="#d8e5dd"/>')
    s.append(f'<text x="{x:.2f}" y="{top+240}" text-anchor="middle" font-size="13" fill="#536f65">{tick}</text>')
for i,(label, values) in enumerate([('Thuli pilot',[32]),('Silero VAD (16 kHz)',[32]),('TEN VAD hops',[10,16]),('WebRTC VAD frames',[10,20,30])]):
    y=top+i*55
    s.append(f'<text x="{left-18}" y="{y+5}" text-anchor="end" font-size="15">{label}</text>')
    for n in values:
        x=left+width*n/40
        s.append(f'<circle cx="{x:.2f}" cy="{y}" r="7" fill="#2f8b72"/>')
        s.append(f'<text x="{x:.2f}" y="{y-13}" text-anchor="middle" font-size="13" fill="#315e51">{n}</text>')
s.extend(['<text x="565" y="427" text-anchor="middle" font-size="14" fill="#536f65">Milliseconds (ms)</text>',
          '<text x="48" y="453" font-size="12" fill="#536f65">Different buffering, state, smoothing and look-ahead mean these are not equivalent pipelines.</text>', '</g></svg>'])
save('frame-duration-comparison',s)
