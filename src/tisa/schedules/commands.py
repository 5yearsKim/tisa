"""Commands used to describe schedule placement and storage effects."""


def place(*tensors, in_bank):
    raise RuntimeError("place is available inside @isa.schedule definitions")


def may_overwrite(*locations):
    raise RuntimeError("may_overwrite is available inside @isa.schedule definitions")


def base(tensor):
    raise RuntimeError("base is available inside @isa.schedule definitions")
