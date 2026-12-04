"""Wrap a verified convolution kernel for the TVM packed ABI."""

from importlib.resources import files
from math import prod
from string import Template

from .matmul_host import _BUFFER_HELPERS, kernel_definition
from .matmul_host import supports as supports


_TEMPLATE = Template(files(__package__).joinpath("conv2d_host_wrapper.cc.in").read_text())


def module_source(symbol, dimensions, kernel_source, kernel_format):
    kernel_symbol, kernel_source = kernel_definition(
        symbol, kernel_source, kernel_format, "tisa_conv2d",
    )
    image, filter_, output = dimensions
    return _TEMPLATE.substitute(
        symbol=symbol, kernel_symbol=kernel_symbol, kernel_source=kernel_source,
        buffer_helpers=_BUFFER_HELPERS,
        image_shape=", ".join(map(str, image)),
        filter_shape=", ".join(map(str, filter_)),
        output_shape=", ".join(map(str, output)),
        image_size=prod(image), filter_size=prod(filter_), output_size=4 * prod(output),
    )
