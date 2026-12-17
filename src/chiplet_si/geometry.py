"""Cross-section geometry of a coupled die-to-die channel.

Two identical signal traces (microstrip) on a dielectric layer over a ground plane:

        air
     ┌──w──┐  s  ┌──w──┐   ─┬─ t
     └─────┘     └─────┘   ─┴─
    ░░░░░░░░ εr, tanδ ░░░░░░░  h
    ▀▀▀▀▀▀▀▀▀ ground ▀▀▀▀▀▀▀▀▀

All lengths are in metres. Two technology families are sampled, with representative
(not PDK-specific) ranges: a silicon-interposer RDL ("advanced package") and an organic
substrate ("standard package").
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

UM = 1e-6
MM = 1e-3
CU_SIGMA = 5.8e7  # S/m


@dataclass(frozen=True)
class CoupledMicrostrip:
    w: float  # trace width
    s: float  # edge-to-edge spacing
    t: float  # trace thickness
    h: float  # dielectric height
    er: float  # relative permittivity at f_ref
    tand: float  # loss tangent at f_ref
    length: float  # channel length
    sigma: float = CU_SIGMA
    f_ref: float = 10e9  # frequency at which er / tand are specified

    def __post_init__(self) -> None:
        for name in ("w", "s", "t", "h", "length", "sigma", "f_ref"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)!r}")
        if not self.er >= 1:
            raise ValueError(f"er must be >= 1, got {self.er!r}")
        if not 0 <= self.tand < 0.2:
            raise ValueError(f"tand must be in [0, 0.2), got {self.tand!r}")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


# Parameter ranges per technology: (low, high). Representative values for a silicon
# interposer redistribution layer and an organic build-up substrate; not from a real PDK.
TECH_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "interposer": {
        "w": (0.8 * UM, 4 * UM),
        "s": (0.8 * UM, 6 * UM),
        "t": (0.5 * UM, 2 * UM),
        "h": (1 * UM, 4 * UM),
        "er": (3.0, 4.2),
        "tand": (0.001, 0.01),
        "length": (0.5 * MM, 4 * MM),
    },
    "organic": {
        "w": (8 * UM, 30 * UM),
        "s": (8 * UM, 45 * UM),
        "t": (8 * UM, 15 * UM),
        "h": (15 * UM, 40 * UM),
        "er": (3.0, 4.0),
        "tand": (0.003, 0.02),
        "length": (2 * MM, 25 * MM),
    },
}

PARAM_NAMES: tuple[str, ...] = ("w", "s", "t", "h", "er", "tand", "length")
