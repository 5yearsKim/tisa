import tisa


@tisa.state
class SampleState:
    spad: tisa.i8[2, 2, 2]
    acc: tisa.i32[2, 2, 2]
    buf: tisa.i8[6]
    softmax_scratch: tisa.i32[4]
    host_i8: tisa.i8[64]
    host_i32: tisa.i32[64]
