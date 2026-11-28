"""Tests for membership-function types on the plaintext backend."""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from secfuzzy import PlaintextBackend, SigmoidMF, TrapezoidalMF, TriangularMF  # noqa: E402
from secfuzzy.backends.base import Backend  # noqa: E402


def test_trapezoidal_shape():
    b = PlaintextBackend()
    mf = TrapezoidalMF(0.0, 2.0, 6.0, 8.0)
    assert mf.eval(b, -1.0) == pytest.approx(0.0)
    assert mf.eval(b, 1.0) == pytest.approx(0.5)
    assert mf.eval(b, 4.0) == pytest.approx(1.0)  # flat top
    assert mf.eval(b, 7.0) == pytest.approx(0.5)
    assert mf.eval(b, 9.0) == pytest.approx(0.0)


def test_trapezoidal_bad_params_raise():
    with pytest.raises(ValueError):
        TrapezoidalMF(0.0, 0.0, 5.0, 10.0)  # a == b


def test_sigmoid_values():
    b = PlaintextBackend()
    mf = SigmoidMF(1.0, 5.0)
    assert mf.eval(b, 5.0) == pytest.approx(0.5)              # center
    assert mf.eval(b, 5.0 + 100) == pytest.approx(1.0, abs=1e-6)
    assert mf.eval(b, 5.0 - 100) == pytest.approx(0.0, abs=1e-6)
    assert mf.eval(b, 6.0) == pytest.approx(1.0 / (1.0 + math.exp(-1.0)))


def test_trapezoidal_needs_secure_compare_on_linear_backend():
    class LinearOnly(Backend):
        name = "linear-only"
        def const(self, x): return float(x)
        def add(self, a, b): return a + b
        def mul(self, a, b): return a * b
        def gaussian(self, x, c, s): return 1.0
    with pytest.raises(NotImplementedError):
        TrapezoidalMF(0.0, 2.0, 6.0, 8.0).eval(LinearOnly(), 4.0)
