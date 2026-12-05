"""Commands used to describe goal contracts and objectives."""


# The goal compiler reads calls to ensure and minimize from the syntax tree
# as symbolic declarations. A direct Python call bypasses the compiler, so it raises.
def ensure(*conditions):
    raise RuntimeError("ensure is available inside goal definitions")


def minimize(metric):
    raise RuntimeError("minimize is available inside goal definitions")


cycles = "cycles"
