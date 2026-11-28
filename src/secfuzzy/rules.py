"""Rules for a 0-order Takagi-Sugeno system.

A rule is: IF v1 IS s1 AND v2 IS s2 ... THEN output = z (a constant).
Antecedents are combined with a t-norm (product or min).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class SugenoRule:
    # list of (variable_name, set_label)
    antecedents: List[Tuple[str, str]]
    # 0-order consequent: a crisp constant
    consequent: float


@dataclass
class RuleBase:
    rules: List[SugenoRule]

    def __iter__(self):
        return iter(self.rules)

    def __len__(self):
        return len(self.rules)


@dataclass
class MamdaniRule:
    # IF v1 IS s1 AND ... THEN output IS <consequent set label>
    antecedents: List[Tuple[str, str]]
    consequent: str  # a set label on the output variable
