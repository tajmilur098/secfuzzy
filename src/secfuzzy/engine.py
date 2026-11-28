"""0-order Takagi-Sugeno inference engine, driven entirely by a Backend.

Pipeline: fuzzify -> fire (t-norm) -> aggregate (Sugeno) -> defuzzify.
The aggregate stage returns (numerator, denominator); the final division is
performed after ``reveal`` so no secure division is required.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from .backends.base import Backend, Value
from .backends.plaintext import PlaintextBackend
from .rules import MamdaniRule, RuleBase, SugenoRule
from .variables import LinguisticVariable


class SugenoEngine:
    def __init__(
        self,
        variables: Dict[str, LinguisticVariable],
        rulebase: RuleBase,
        backend: Backend,
        tnorm: str = "product",
    ):
        if tnorm not in ("product", "min"):
            raise ValueError("tnorm must be 'product' or 'min'")
        self.variables = variables
        self.rulebase = rulebase
        self.backend = backend
        self.tnorm = tnorm

    def _firing_strength(self, rule: SugenoRule, inputs: Dict[str, Value]) -> Value:
        degrees = []
        for var_name, set_label in rule.antecedents:
            mf = self.variables[var_name].sets[set_label]
            degrees.append(mf.eval(self.backend, inputs[var_name],
                                   domain=self.variables[var_name].domain))
        w = degrees[0]
        for d in degrees[1:]:
            if self.tnorm == "product":
                w = self.backend.mul(w, d)
            else:  # min
                w = self.backend.minimum(w, d)
        return w

    def aggregate(self, inputs: Dict[str, Value]) -> Tuple[Value, Value]:
        """Return (numerator, denominator) in the backend domain."""
        b = self.backend
        num = b.const(0.0)
        den = b.const(0.0)
        for rule in self.rulebase:
            w = self._firing_strength(rule, inputs)
            num = b.add(num, b.mul(w, b.const(rule.consequent)))
            den = b.add(den, w)
        return num, den

    def infer(self, inputs: Dict[str, float]) -> float:
        """Full inference. Inputs are lifted via the backend; output is crisp."""
        b = self.backend
        lifted = {k: b.encrypt(v) for k, v in inputs.items()}
        num, den = self.aggregate(lifted)
        d = b.reveal(den)
        if d == 0:
            raise ZeroDivisionError("no rule fired (denominator is zero)")
        return b.reveal(num) / d


class MamdaniEngine:
    """Mamdani inference: min implication, max aggregation, centroid defuzz.

    The output universe is discretized into ``resolution`` public sample
    points. At each point the aggregated membership is
    ``max_r( min(w_r, mu_consequent_r(y)) )``, where the firing strength
    ``w_r`` is private (backend value) and the consequent membership at the
    public point ``y`` is a public constant. Centroid numerator and
    denominator are returned via the backend; the client divides.

    Secure cost: every ``min`` and ``max`` here needs a secure comparison
    (e.g. SWIFT) under encryption. The plaintext backend runs it directly;
    wrap any backend in CountingBackend to tally those operations.
    """

    def __init__(
        self,
        input_vars: Dict[str, LinguisticVariable],
        output_var: LinguisticVariable,
        output_domain: Tuple[float, float],
        rules: List[MamdaniRule],
        backend: Backend,
        tnorm: str = "min",
        resolution: int = 101,
    ):
        if tnorm not in ("min", "product"):
            raise ValueError("tnorm must be 'min' or 'product'")
        self.input_vars = input_vars
        self.output_var = output_var
        self.lo, self.hi = output_domain
        self.rules = rules
        self.backend = backend
        self.tnorm = tnorm
        self.resolution = resolution
        self._plain = PlaintextBackend()  # public-value computations
        step = (self.hi - self.lo) / (resolution - 1)
        self._ys = [self.lo + step * k for k in range(resolution)]

    def _firing(self, rule: MamdaniRule, inputs: Dict[str, Value]) -> Value:
        b = self.backend
        degrees = []
        for var_name, set_label in rule.antecedents:
            mf = self.input_vars[var_name].sets[set_label]
            degrees.append(mf.eval(b, inputs[var_name],
                                   domain=self.input_vars[var_name].domain))
        w = degrees[0]
        for d in degrees[1:]:
            w = b.mul(w, d) if self.tnorm == "product" else b.minimum(w, d)
        return w

    def infer(self, inputs: Dict[str, float]) -> float:
        b = self.backend
        lifted = {k: b.encrypt(v) for k, v in inputs.items()}
        strengths = [self._firing(r, lifted) for r in self.rules]

        num = b.const(0.0)
        den = b.const(0.0)
        for y in self._ys:
            agg = None
            for rule, w in zip(self.rules, strengths):
                mu_out = self.output_var.sets[rule.consequent].eval(self._plain, y)
                clipped = b.minimum(w, b.const(mu_out))  # min implication
                agg = clipped if agg is None else b.maximum(agg, clipped)
            num = b.add(num, b.mul(agg, b.const(y)))
            den = b.add(den, agg)

        d = b.reveal(den)
        if d == 0:
            raise ZeroDivisionError("aggregated output is empty (no rule fired)")
        return b.reveal(num) / d
