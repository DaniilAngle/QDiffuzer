from .base import Backend, CompileResult
from .cirq_backend import CirqBackend
from .qiskit_backend import QiskitBackend
from .reference import FaultyBackend, MutantBackend, ReferenceBackend
from .tket_backend import TketBackend

ALL = {b.name: b for b in (QiskitBackend, TketBackend, CirqBackend, ReferenceBackend, MutantBackend, FaultyBackend)}
DEFAULT = ["qiskit", "tket", "cirq"]


def get(name: str) -> Backend:
    return ALL[name]()


def available(names=None) -> list[str]:
    return [n for n in (names or DEFAULT) if ALL[n].available()]
