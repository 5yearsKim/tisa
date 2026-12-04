"""Commands used to describe goal contracts and objectives."""


def ensure(condition):
    raise RuntimeError("ensure is available inside @isa.goal definitions")


def minimize(metric):
    raise RuntimeError("minimize is available inside @isa.goal definitions")


cycles = "cycles"
