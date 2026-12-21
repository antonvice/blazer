"""Emit one Metal function for ggml, using the measured Mojo implementation."""
from max.gpu.host import DeviceContext
from m4_verify import verify


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[verify[7]]()
