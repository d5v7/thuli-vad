"""Export trained weights to the shared ONNX inference contract."""
import argparse
import os
import tempfile
from pathlib import Path
import torch
from torch import nn
from . import FRAME_SAMPLES
from .model import ThuliVAD


class ProbabilityModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, audio):
        return torch.sigmoid(self.model(audio))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    model = ThuliVAD()
    model.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True))
    model.eval()
    output = Path(args.output)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix='.onnx', delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        torch.onnx.export(ProbabilityModel(model), torch.zeros(1, FRAME_SAMPLES), str(temp_path),
                          input_names=['audio'], output_names=['speech_probability'],
                          opset_version=17, dynamo=False)
        size = temp_path.stat().st_size
        if size >= 1_000_000:
            raise ValueError(f'ONNX model is {size} bytes; must be under 1,000,000 bytes')
        os.replace(temp_path, output)
        print(f'Exported {output}: {size} bytes')
    finally:
        temp_path.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
