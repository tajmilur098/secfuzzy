"""CKKS backend using TenSEAL (approximate FHE).

This implements the path needed by the 0-order Sugeno engine: ``const``,
``encrypt``, ``add``, ``mul`` and all four membership shapes (``gaussian``,
``sigmoid``, ``triangular``, ``trapezoidal``) as polynomial approximations,
so no secure comparison is used under the product t-norm. It does NOT provide
``maximum``/``minimum`` — those need the SWIFT-style secure comparison protocol
and are required only for the min t-norm or Mamdani aggregation.

Import is guarded: if TenSEAL is not installed, constructing this backend
raises a clear error. Run on a machine with ``pip install tenseal``.

Membership approximation:
  Each membership is approximated by a polynomial. The input is first linearly
  rescaled from the variable's own ``domain`` to [-1, 1] before fitting and
  before evaluation. Using each variable's own domain keeps every in-domain
  input inside the fitted window (no extrapolation blow-up) and is far better
  conditioned than fitting on the raw domain, so a moderate degree tracks the
  shape across the whole range instead of drifting at the tails.

Security / correctness notes:
  * The client owns the secret key, encrypts its input, and performs the final
    division after ``reveal`` (decrypt). The server never decrypts.
  * CKKS is approximate, so outputs differ slightly from plaintext.
  * Parameters below target the depth of: a linear rescale, a degree-``degree``
    polynomial, and up to a 3-antecedent product. The default 9-prime chain
    gives 7 multiplicative levels, within the 128-bit budget at
    ``poly_modulus_degree=16384``. Deeper rule bases or higher degree need a
    longer chain and/or a larger ring — tune and re-measure.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

from .base import Backend, Value

try:  # pragma: no cover - exercised only where tenseal is installed
    import numpy as np
    import tenseal as ts

    _HAVE_TENSEAL = True
except Exception:  # noqa: BLE001
    _HAVE_TENSEAL = False


# Max total coefficient-modulus bits for 128-bit security, by ring dimension,
# from the Homomorphic Encryption Standard (HomomorphicEncryption.org).
_HE_STD_128 = {1024: 27, 2048: 54, 4096: 109, 8192: 218, 16384: 438, 32768: 881}


class CKKSBackend(Backend):
    name = "ckks"

    def __init__(
        self,
        domain: Tuple[float, float] = (0.0, 10.0),
        degree: int = 14,
        poly_modulus_degree: int = 16384,
        coeff_mod_bit_sizes=(60, 40, 40, 40, 40, 40, 40, 40, 60),
        global_scale_bits: int = 40,
    ):
        if not _HAVE_TENSEAL:
            raise ImportError(
                "CKKSBackend needs TenSEAL. Install it with: pip install tenseal"
            )
        # Security check against the 128-bit HE standard bound.
        bound = _HE_STD_128.get(poly_modulus_degree)
        total_bits = sum(coeff_mod_bit_sizes)
        if bound is not None and total_bits > bound:
            raise ValueError(
                f"coefficient modulus is {total_bits} bits, above the {bound}-bit "
                f"budget for 128-bit security at poly_modulus_degree="
                f"{poly_modulus_degree}. Shorten the chain or raise the ring size."
            )
        self.security_level_bits = 128 if bound is not None else None
        self.poly_modulus_degree = poly_modulus_degree
        self.total_coeff_bits = total_bits
        self.context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_modulus_degree,
            coeff_mod_bit_sizes=list(coeff_mod_bit_sizes),
        )
        self.context.global_scale = 2 ** global_scale_bits
        self.context.generate_galois_keys()
        self.context.generate_relin_keys()
        self.domain = domain
        self.degree = degree
        lo, hi = domain
        self._mid = (lo + hi) / 2.0
        self._half = (hi - lo) / 2.0
        self._poly_cache: Dict[Tuple[float, float], list] = {}

    @classmethod
    def for_params(cls, degree: int = 8, max_antecedents: int = 2, **kw):
        """Build a backend whose modulus chain fits a Sugeno circuit's depth.

        Multiplicative depth = rescale(1) + polynomial(degree.bit_length()) +
        product(max_antecedents - 1) + consequent(1). The polynomial term is
        ``degree.bit_length()`` (= floor(log2 degree) + 1), which matches
        TenSEAL's ``polyval`` depth at powers of two (degree 8 needs 4 levels,
        not 3) and never under-provisions. The smallest ring whose 128-bit
        budget holds a chain of that many levels is chosen: ring 16384 (40-bit
        levels) for up to seven levels, else ring 32768 (50-bit levels, more
        precision) for deeper rule bases or higher degree.
        """
        poly_depth = max(1, int(degree).bit_length())
        levels = 1 + poly_depth + max(0, max_antecedents - 1) + 1
        if levels <= 7:
            ring, inner = 16384, 40
        else:
            ring, inner = 32768, 50
        chain = (60,) + (inner,) * levels + (60,)
        return cls(degree=degree, poly_modulus_degree=ring,
                   coeff_mod_bit_sizes=chain, global_scale_bits=inner, **kw)

    # --- lifting -------------------------------------------------------
    def const(self, x: float) -> float:
        return float(x)

    def encrypt(self, x: float) -> Value:
        return ts.ckks_vector(self.context, [float(x)])

    @staticmethod
    def _is_ct(v) -> bool:
        return _HAVE_TENSEAL and isinstance(v, ts.CKKSVector)

    # --- arithmetic ----------------------------------------------------
    def add(self, a: Value, b: Value) -> Value:
        if self._is_ct(a):
            return a + b
        if self._is_ct(b):
            return b + a
        return a + b

    def mul(self, a: Value, b: Value) -> Value:
        if self._is_ct(a):
            return a * b
        if self._is_ct(b):
            return b * a
        return a * b

    # --- membership (polynomial approximations) ------------------------
    def _window(self, domain):
        """Rescale window (mid, half, lo, hi) for a variable's domain.

        Fitting and evaluating in u = (x - mid) / half, with u in [-1, 1]
        across the whole variable range, keeps the polynomial well
        conditioned and keeps every in-domain input inside the fitted
        window (no extrapolation blow-up). Falls back to the backend's
        default domain when the caller supplies none.
        """
        lo, hi = domain if domain is not None else self.domain
        return (lo + hi) / 2.0, (hi - lo) / 2.0, lo, hi

    def _fit(self, key, fn, mid: float, half: float) -> list:
        """Cache a degree-`degree` polynomial (in the rescaled u) fit to fn."""
        if key not in self._poly_cache:
            us = np.linspace(-1.0, 1.0, 256)
            xs = mid + half * us
            ys = np.array([float(fn(float(x))) for x in xs])
            # polyfit returns highest-degree first; TenSEAL wants c0..cn
            self._poly_cache[key] = np.polyfit(us, ys, self.degree)[::-1].tolist()
        return self._poly_cache[key]

    def _eval(self, coeffs, x, mid: float, half: float):
        if self._is_ct(x):
            # rescale x -> u in [-1, 1] (one ciphertext-plaintext mul + add)
            u = (x - mid) * (1.0 / half)
            return u.polyval(coeffs)
        u = (x - mid) / half
        return float(np.polyval(coeffs[::-1], u))

    def gaussian(self, x: Value, center: float, sigma: float, domain=None) -> Value:
        mid, half, lo, hi = self._window(domain)
        fn = lambda xx: math.exp(-((xx - center) ** 2) / (2.0 * sigma * sigma))
        return self._eval(self._fit(("gauss", center, sigma, lo, hi), fn, mid, half), x, mid, half)

    def sigmoid(self, x: Value, slope: float, center: float, domain=None) -> Value:
        mid, half, lo, hi = self._window(domain)
        fn = lambda xx: 1.0 / (1.0 + math.exp(-slope * (xx - center)))
        return self._eval(self._fit(("sigmoid", slope, center, lo, hi), fn, mid, half), x, mid, half)

    def triangular(self, x: Value, a: float, b: float, c: float, domain=None) -> Value:
        fn = lambda xx: max(min((xx - a) / (b - a), (c - xx) / (c - b)), 0.0)
        mid, half, lo, hi = self._window(domain)
        return self._eval(self._fit(("tri", a, b, c, lo, hi), fn, mid, half), x, mid, half)

    def trapezoidal(self, x: Value, a: float, b: float, c: float, d: float, domain=None) -> Value:
        fn = lambda xx: max(min((xx - a) / (b - a), min((d - xx) / (d - c), 1.0)), 0.0)
        mid, half, lo, hi = self._window(domain)
        return self._eval(self._fit(("trap", a, b, c, d, lo, hi), fn, mid, half), x, mid, half)

    # --- revealing -----------------------------------------------------
    def reveal(self, a: Value) -> float:
        if self._is_ct(a):
            return float(a.decrypt()[0])
        return float(a)

    # --- security ------------------------------------------------------
    def describe_security(self) -> str:
        lvl = f"{self.security_level_bits}-bit" if self.security_level_bits else "unverified"
        return (
            f"CKKS, ring dimension {self.poly_modulus_degree}, "
            f"coefficient modulus {self.total_coeff_bits} bits, "
            f"security level {lvl} (HE standard, 128-bit tables)."
        )
