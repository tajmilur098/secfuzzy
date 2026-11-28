# SecFuzzy — Architecture

> Working name. A reusable toolkit for **secure fuzzy inference**: a client gets
> the output of a fuzzy inference system (FIS) without revealing its private
> input to the server that holds the rule base.

## 1. Goal and threat model

- **Parties.** Client `C` holds a private input vector `x`. Server `S` holds the
  FIS (membership functions + rules). `C` learns the fuzzy output; `S` learns
  nothing about `x`.
- **Model.** Semi-honest (honest-but-curious) two-party computation.
- **Positioning.** Not the first *method* for private fuzzy inference
  (cf. PrivDNFIS, AAAI 2025). The contribution is the first open, reusable
  *tool*: classic Mamdani/Sugeno support, a clean API, and a pluggable crypto
  backend. Non-linear primitives (secure max / compare) follow SWIFT (TIFS 2025).

## 2. Layered design

```
┌─────────────────────────────────────────────────────────┐
│ 1. FIS definition layer   variables, membership, rules    │  public (server)
├─────────────────────────────────────────────────────────┤
│ 2. Inference engine       fuzzify → fire → aggregate →    │  backend-agnostic
│                           defuzzify, as abstract ops       │
├─────────────────────────────────────────────────────────┤
│ 3. Crypto-backend         add, mul, gaussian, max, min    │  pluggable
│    · PlaintextBackend  (runs now, reference + tests)       │
│    · CKKSBackend       (TenSEAL/OpenFHE — stub)            │
│    · SecureCmpBackend  (SWIFT-style max/compare — stub)    │
├─────────────────────────────────────────────────────────┤
│ 4. Protocol / orchestration   client↔server, encoding      │  simulated now
└─────────────────────────────────────────────────────────┘
```

The engine (layer 2) is written **only** in terms of layer-3 operations. The
same engine therefore runs in plaintext today and over encrypted values once a
crypto backend is supplied — no engine changes.

## 3. Modules

| Module | Responsibility | Status |
|---|---|---|
| `secfuzzy/variables.py` | Linguistic variables, Gaussian/Triangular membership | done |
| `secfuzzy/rules.py` | Sugeno rule + rule base | done |
| `secfuzzy/backends/base.py` | Backend interface (op set) | done |
| `secfuzzy/backends/plaintext.py` | Reference backend (real numbers) | done |
| `secfuzzy/backends/he_stub.py` | CKKS / secure-compare backend seams | stub |
| `secfuzzy/engine.py` | 0-order Sugeno engine, backend-driven | done |
| `secfuzzy/protocol.py` | client/server orchestration | later |
| `examples/tipping.py` | 0-order Sugeno demo | done |
| `tests/` | correctness of engine on plaintext backend | done |

## 4. Process (data flow)

1. **Fuzzification.** For each input variable, evaluate its membership
   functions → membership degrees.
2. **Rule firing.** Combine antecedent degrees with a t-norm → firing strength
   `w_i` per rule.
3. **Aggregation.** 0-order Sugeno: accumulate `num = Σ w_i·z_i` and
   `den = Σ w_i`.
4. **Defuzzification.** Output `= num / den`. The division is done by the client
   after revealing `num` and `den`, so no secure division is needed.

## 5. Operator → primitive map

| Fuzzy step | Math | Plaintext | HE-friendly route | Secure primitive |
|---|---|---|---|---|
| Gaussian MF | `exp(-(x-c)²/2σ²)` | direct | degree-d polynomial | CKKS add/mul |
| Triangular MF | piecewise-linear | direct | — | secure compare/max |
| Product t-norm | `∏ μ` | `mul` | `mul` | CKKS mul |
| Min t-norm | `min μ` | `min` | — | SWIFT compare |
| Sum aggregation | `Σ` | `add` | `add` | CKKS add |
| Max aggregation | `max` | `max` | — | SWIFT max |
| Sugeno defuzz | `Σwz / Σw` | `div` | return `(num,den)` | client-side division |

**Design consequence.** 0-order Sugeno with the **product** t-norm is entirely
CKKS-expressible (add/mul + polynomial): all four membership shapes (Gaussian,
sigmoid, triangular, trapezoidal) are evaluated as polynomials — triangular and
trapezoidal via a domain-aware polynomial approximation — so no secure
comparison is needed, and only the final division is handed to the client. That
is the secure-friendly core. The **min** t-norm and **Mamdani** aggregation need
secure `min`/`max`, which is where the SWIFT ReLU/max-pooling (or a
function-secret-sharing) protocol plugs in; their cost is quantified as future
work.

## 6. What runs now vs. needs the HE stack

- **Now (offline sandbox):** the full pipeline on `PlaintextBackend` —
  membership, product/min t-norms, Sugeno aggregation, client-side defuzz,
  example, and tests.
- **Needs a networked machine with an HE library:** `CKKSBackend`
  (add/mul/gaussian-as-polynomial), `SecureCmpBackend` (max/min via SWIFT), and
  the real `protocol.py` message flow.

## 7. Open decisions

- SWIFT attribution: cite as prior work, or as the author's own — affects the
  paper only, not the code.
- Mamdani in v1, or v1.5 after the Sugeno core lands.
