#!/usr/bin/env python3
"""Converts an ONNX export of a YOLO detector into the three files the app imports: model.param, model.bin and model.json.

The app runs NCNN and TFLite models; ONNX Runtime is not in it. An ONNX model goes through the same converter
(pnnx) that the NCNN export in export_to_ncnn.py uses, so the result is an ordinary NCNN model.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

from google.protobuf.message import DecodeError
import onnx
import pnnx

from export_to_ncnn import write_model_description
from training_config import load_config

# The app's square holds three colour channels; a batch of one picture is all it ever runs.
CHANNELS = 3
# Above this input size a model does several times the work of the sizes phones keep up with (docs/Training.md).
LARGEST_QUICK_SIZE = 320


def read_dimension(dimension) -> int | None:
    """One dimension of an ONNX tensor shape: its fixed size, or None when the model leaves it open."""
    return dimension.dim_value if dimension.HasField("dim_value") and dimension.dim_value > 0 else None


def read_input_size(model: onnx.ModelProto, requested: int | None) -> int:
    """The side of the square picture the model reads. A model with an open size needs `requested`."""
    weights = {initializer.name for initializer in model.graph.initializer}
    inputs = [tensor for tensor in model.graph.input if tensor.name not in weights]
    if len(inputs) != 1:
        raise SystemExit(f"ERROR: The model takes {len(inputs)} inputs; a detector takes one picture.")
    dims = [read_dimension(d) for d in inputs[0].type.tensor_type.shape.dim]
    if len(dims) != 4 or dims[0] not in (1, None) or dims[1] not in (CHANNELS, None):
        raise SystemExit(f"ERROR: The model's input has the shape {dims}, not one RGB picture as [1, 3, size, size].")
    height, width = dims[2], dims[3]
    if height is not None and width is not None and height != width:
        raise SystemExit(f"ERROR: The model reads {width}x{height} pictures; the app gives it a square.")
    fixed = height or width
    if fixed is not None:
        if requested is not None and requested != fixed:
            raise SystemExit(f"ERROR: The model reads {fixed} px pictures, not the {requested} px asked for.")
        return fixed
    if requested is None:
        raise SystemExit("ERROR: The model leaves its picture size open. Give the size it was trained for with --size.")
    return requested


def run_pnnx(onnx_path: Path, size: int, work: Path) -> tuple[Path, Path]:
    """Converts the model with pnnx in `work` and returns the NCNN param and bin it wrote."""
    param = work / "model.ncnn.param"
    weights = work / "model.ncnn.bin"
    # pnnx also writes its own intermediate files; naming them keeps them in the work folder.
    command = [
        pnnx.EXEC_PATH, str(onnx_path), f"inputshape=[1,{CHANNELS},{size},{size}]f32", "fp16=0",
        f"ncnnparam={param}", f"ncnnbin={weights}", f"ncnnpy={work / 'model_ncnn.py'}",
        f"pnnxparam={work / 'model.pnnx.param'}", f"pnnxbin={work / 'model.pnnx.bin'}",
        f"pnnxpy={work / 'model_pnnx.py'}", f"pnnxonnx={work / 'model.pnnx.onnx'}",
    ]
    # pnnx prints bytes that are not in Windows' default code page; decoding with it fails in a reader thread.
    result = subprocess.run(command, cwd=work, capture_output=True, encoding="utf-8", errors="replace", check=False)
    if result.returncode != 0 or not param.is_file() or not weights.is_file():
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-15:])
        raise SystemExit(f"ERROR: pnnx could not convert {onnx_path.name} (exit code {result.returncode}):\n{tail}")
    return param, weights


def convert(onnx_path: Path, size: int | None, config_path: Path | None) -> int:
    """Converts one ONNX model and writes the app's three files to the export folder."""
    onnx_path = onnx_path.resolve()
    if not onnx_path.is_file():
        print(f"ERROR: Missing ONNX file: {onnx_path}")
        return 2
    try:
        model = onnx.load(str(onnx_path), load_external_data=False)
    except DecodeError as error:
        print(f"ERROR: {onnx_path.name} is not an ONNX model ({error})")
        return 2
    input_size = read_input_size(model, size)
    if input_size > LARGEST_QUICK_SIZE:
        print(f"WARNING: The model reads {input_size} px pictures. Phones keep up with a game at 256 or 320 px; "
              f"re-export it at one of those if you have its weights.")

    cfg = load_config(config_path)
    export_dir = cfg.paths.output_dir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        param, weights = run_pnnx(onnx_path, input_size, Path(work))
        shutil.copy2(param, export_dir / "model.param")
        shutil.copy2(weights, export_dir / "model.bin")
    write_model_description(export_dir / "model.json", input_size)

    print(f"Converted {onnx_path.name} at {input_size} px into {export_dir}")
    print("Import model.param and model.bin on the phone (Models, Import). model.json is for publishing it in the "
          "model store (model/README.md).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert an ONNX YOLO detector into the app's NCNN files")
    parser.add_argument("onnx", type=Path, help="Path to the .onnx file")
    parser.add_argument("--size", type=int, default=None, help="Picture size, for a model that leaves it open")
    parser.add_argument("--config", type=Path, default=None, help="Path to config/config.ini")
    args = parser.parse_args()
    return convert(args.onnx, args.size, args.config)


if __name__ == "__main__":
    raise SystemExit(main())
