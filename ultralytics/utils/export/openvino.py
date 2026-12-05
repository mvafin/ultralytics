# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ultralytics.utils import LOGGER


def _op_scope(name: str) -> str | None:
    """Return the PyTorch module path an OpenVINO op name was converted from, or None for unscoped ops.

    TorchScript names ops `__module.<path>/aten::<op>/<Type>`; torch.export names them `<path>/<node>/aten.<op>/<Type>`,
    or `<node>/aten.<op>/<Type>` outside any submodule. Ops created by the frontend itself carry no scope in either.
    """
    if name.startswith("__module."):
        return name[len("__module.") :].split("/", 1)[0]
    parts = name.split("/")
    return parts[0] if len(parts) > 3 and parts[2].startswith("aten.") else None


def torch2openvino(
    model: torch.nn.Module,
    im: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    output_dir: Path | str | None = None,
    dynamic: bool = False,
    quantize: int | str | None = None,
    calibration_dataset: Any | None = None,
    device: str | None = None,
    prefix: str = "",
    dynamo: bool = False,
) -> Any:
    """Export a PyTorch model to OpenVINO format with optional INT8 quantization.

    Args:
        model (torch.nn.Module): The model to export (may be NMS-wrapped).
        im (torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...]): Example input tensor(s) for tracing.
        output_dir (Path | str | None): Directory to save the exported OpenVINO model.
        dynamic (bool): Whether to use dynamic input shapes.
        quantize (int | str | None): Precision scheme, e.g. 16 for FP16 or 8 for INT8.
        calibration_dataset (nncf.Dataset | None): Dataset for INT8 calibration (required when ``quantize=8``).
        device (str | None): Inference device; ``npu`` selects symmetric INT8 activations for CNN detection heads.
        prefix (str): Prefix for log messages.
        dynamo (bool): Use experimental torch.export conversion instead of TorchScript (requires torch>=2.6).

    Returns:
        (ov.Model): The converted OpenVINO model.
    """
    import openvino as ov

    LOGGER.info(f"\n{prefix} starting export with openvino {ov.__version__}...")

    input_shape = [i.shape for i in im] if isinstance(im, (list, tuple)) else im.shape
    if dynamo:
        from inspect import signature

        from ultralytics.utils.checks import check_version

        check_version(torch.__version__, ">=2.6.0", name="torch", hard=True)
        if "dynamo" not in signature(ov.convert_model).parameters:
            raise RuntimeError("dynamo=True requires an OpenVINO build with convert_model(dynamo=...) support.")
        if dynamic:
            from torch.export import Dim

            stride = getattr(model, "stride", None)
            if stride is None:
                stride = getattr(getattr(model, "model", None), "stride", 32)
            stride = int(torch.as_tensor(stride).max())
            nms_args = getattr(model, "args", None)
            batch = Dim.AUTO(min=1, max=nms_args.batch) if getattr(nms_args, "nms", False) else Dim.AUTO
            # Spatial sizes are stride multiples (at least two strides), which keeps skip-connection concats aligned.
            # Stating this as a derived Dim spares torch.export nested floor-division guards it cannot solve (YOLOv9).
            if stride > 1:
                h, w = stride * Dim("height", min=2), stride * Dim("width", min=2)
            else:  # stride-free models (classification): let torch.export infer the bounds
                h = w = Dim.AUTO(min=2)
            spec = {0: batch, 2: h, 3: w}
            inputs = tuple(im) if isinstance(im, (list, tuple)) else (im,)
            program = torch.export.export(model, inputs, dynamic_shapes=tuple(spec for _ in inputs))
            ov_model = ov.convert_model(program)
        else:
            shapes = input_shape if isinstance(im, (list, tuple)) else [input_shape]
            ov_model = ov.convert_model(model, input=shapes, example_input=im, dynamo=True)
    else:
        # Hand OpenVINO an already-traced ScriptModule (torchscript/coreml exports trace the same way), not a raw
        # nn.Module, so it doesn't re-trace internally with check_trace=True - that re-trace-and-diff sanity check is
        # non-deterministic on NMS models and fails with "Graphs differed across invocations!". check_trace=False skips
        # the same check on our own trace.
        ts = torch.jit._trace.trace(model, im, strict=False, check_trace=False)
        ov_model = ov.convert_model(ts, input=None if dynamic else input_shape, example_input=im)
    if quantize == 8:
        import nncf

        from ultralytics.nn.modules import Depth, Detect, RTDETRDecoder

        name, head = next(
            ((n, m) for n, m in model.named_modules() if isinstance(m, (Depth, Detect, RTDETRDecoder))), ("", None)
        )
        ignored_scope = None
        # Keep the head decode float: one INT8 scale over boxes and scores, or over the exp of depth, clips it
        if head is not None:
            ignored = []
            for op in ov_model.get_ordered_ops():
                scope = _op_scope(op.get_friendly_name())
                if (
                    op.get_type_name() == "Sigmoid"
                    or (scope is not None and (scope == name or scope.startswith(f"{name}.dfl")))
                    # Unscoped ops stay float: NMSModel's IoU math (quantizing it drops boxes) and stray frontend ops
                    or (scope is None and op.get_type_name() not in {"Parameter", "Constant", "Result"})
                ):
                    ignored.append(op.get_friendly_name())
            ignored_scope = nncf.IgnoredScope(names=ignored)
        ov_model = nncf.quantize(
            model=ov_model,
            calibration_dataset=calibration_dataset,
            # NPU runs CNN detection heads about 2x faster with symmetric activations; CPU and GPU gain little
            preset=nncf.QuantizationPreset.PERFORMANCE
            if isinstance(head, Detect) and str(device).lower().startswith("npu")
            else nncf.QuantizationPreset.MIXED,
            model_type=nncf.ModelType.TRANSFORMER if isinstance(head, RTDETRDecoder) else None,
            # Calibrate on the full dataset like other INT8 backends, not nncf's 300-batch default
            subset_size=calibration_dataset.get_length() or 300,
            ignored_scope=ignored_scope,
        )

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "model.xml"
        ov.save_model(ov_model, output_file, compress_to_fp16=quantize == 16)
    return ov_model
