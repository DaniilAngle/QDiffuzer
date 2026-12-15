from __future__ import annotations

from dataclasses import dataclass, field

from ..circuit import Circuit


@dataclass
class CompileResult:
    circuit: Circuit                       # output, on physical qubits 0..n-1
    initial_layout: list[int] | None = None  # virtual v -> physical qubit at input
    final_layout: list[int] | None = None    # virtual v -> physical qubit at output
    meta: dict = field(default_factory=dict)


class Backend:
    """A compiler under test.

    Subclasses implement `available`, `configs`, `versions`, `compile` and
    `repro_script`. `compile` must raise on compiler failure: exceptions are
    recorded as crash findings.
    """

    name: str = "base"

    @classmethod
    def available(cls) -> bool:
        return True

    def configs(self) -> list[str]:
        raise NotImplementedError

    def versions(self) -> dict[str, str]:
        return {}

    def supported_gates(self) -> set[str] | None:
        """Input gates this backend accepts; None = everything in the generator."""
        return None

    def compile(self, circ: Circuit, config: str, seed: int) -> CompileResult:
        raise NotImplementedError

    def repro_script(self, circ: Circuit, config: str, seed: int) -> str:
        """Standalone script using only the compiler's own library, so a
        maintainer can reproduce without installing the fuzzer."""
        raise NotImplementedError
