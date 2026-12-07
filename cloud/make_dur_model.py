"""Expose Kokoro's per-phoneme durations as an output named "duration" (int64), which
kokoro-onnx >= 0.6 detects (Kokoro.has_timings) to return phoneme timings from create_timed()."""
import sys, onnx
from onnx import helper, TensorProto
src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
m.graph.node.append(helper.make_node("Cast", ["/encoder/Clip_output_0"], ["duration"], to=TensorProto.INT64))
m.graph.output.append(helper.make_tensor_value_info("duration", TensorProto.INT64, None))
onnx.save(m, dst)
