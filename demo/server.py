"""Local-only server for the microphone VAD demo."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model.inference import Detector

FILES = {
    '/': (ROOT / 'demo' / 'index.html', 'text/html; charset=utf-8'),
    '/app.js': (ROOT / 'demo' / 'app.js', 'text/javascript; charset=utf-8'),
    '/worklet.js': (ROOT / 'demo' / 'worklet.js', 'text/javascript; charset=utf-8'),
    '/decision.js': (ROOT / 'web' / 'decision.js', 'text/javascript; charset=utf-8'),
}


def make_handler(detector):
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, code, body, content_type):
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            resource = FILES.get(self.path)
            if resource is None:
                self.send_error(404)
                return
            path, content_type = resource
            self.send_bytes(200, path.read_bytes(), content_type)

        def do_POST(self):
            if self.path != '/probabilities':
                self.send_error(404)
                return
            origin = self.headers.get('Origin')
            host = self.headers.get('Host', '')
            if host not in (f'localhost:{self.server.server_port}', f'127.0.0.1:{self.server.server_port}') or (origin and origin != f'http://{host}'):
                self.send_error(403)
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length <= 0 or length > 8192 or length % (512 * 4):
                    raise ValueError('Expected 1 to 4 complete frames')
                payload = self.rfile.read(length)
                if len(payload) != length:
                    raise ValueError('Incomplete request')
                frames = np.frombuffer(payload, dtype='<f4').reshape(-1, 512)
                probabilities = [detector.probability(frame) for frame in frames]
            except ValueError as exc:
                self.send_bytes(400, json.dumps({'error': str(exc)}).encode(), 'application/json')
                return
            self.send_bytes(200, json.dumps({'probabilities': probabilities}).encode(), 'application/json')

        def log_message(self, format, *args):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=str(ROOT / 'model-card' / 'thuli-vad-multilingual.onnx'))
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    if not Path(args.model).is_file():
        parser.error(f'Model not found: {args.model}')
    try:
        detector = Detector(args.model)
    except ImportError:
        parser.error("Install dependencies with: python -m pip install -e '.[inference]'")
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(detector))
    print(f'Open http://localhost:{args.port} in your browser. Press Ctrl+C to stop.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
