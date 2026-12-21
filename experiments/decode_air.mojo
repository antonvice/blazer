"""Export only the single-position version of the two-row Mojo kernel."""
from max.gpu.host import DeviceContext
from m4_verify import verify


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[verify[8]]()
