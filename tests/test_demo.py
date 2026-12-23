import io
import json
from types import SimpleNamespace

import numpy as np

from demo.server import make_handler


class FakeDetector:
    def probability(self, frame):
        assert frame.shape == (512,)
        return float(frame[0])


def request(body, origin=None):
    handler = object.__new__(make_handler(FakeDetector()))
    handler.path = '/probabilities'
    handler.headers = {'Host': 'localhost:8765', 'Content-Length': str(len(body))}
    if origin:
        handler.headers['Origin'] = origin
    handler.server = SimpleNamespace(server_port=8765)
    handler.rfile = io.BytesIO(body)
    result = {}
    handler.send_bytes = lambda code, payload, content_type: result.update(code=code, body=payload)
    handler.send_error = lambda code: result.update(code=code)
    handler.do_POST()
    return result


def test_demo_endpoint_validates_frames_and_origin():
    data = np.full((4, 512), 0.25, dtype='<f4').tobytes()
    response = request(data)
    assert response['code'] == 200
    assert json.loads(response['body']) == {'probabilities': [0.25] * 4}
    assert request(b'bad')['code'] == 400
    assert request(data, origin='http://example.com')['code'] == 403
