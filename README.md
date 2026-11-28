# SecFuzzy

**An open-source toolkit for privacy-preserving fuzzy inference.**

SecFuzzy lets a client obtain the output of a fuzzy inference system without
revealing its input to the server that holds the rule base. A backend-agnostic
engine runs the *same* fuzzy model in plaintext or over homomorphically
encrypted data: define the system once, then choose a backend.

- **Secure.** A CKKS backend evaluates a zero-order Takagi–Sugeno system on the
  client's encrypted input. The server computes on ciphertext and never sees the
  plaintext input or output.
- **Reusable.** Define a fuzzy system in code or in a JSON/YAML config file, run
  it from Python, the command line, or a browser UI.
- **Reproducible.** Worked examples, a benchmark, figure scripts, tests, and CI.

## Purpose

Fuzzy inference systems are interpretable and widely used in medical scoring,
risk assessment, and control — domains that often handle sensitive data. When
such a system runs as a cloud service, the client must send its raw input to the
server. SecFuzzy removes that exposure: the client encrypts its input, the
server evaluates the fuzzy rules homomorphically, and only the client decrypts.

## Installation

```bash
git clone https://github.com/tajmilur098/secfuzzy.git
cd secfuzzy
pip install -e .                 # core engine, no extra dependencies
pip install -e ".[he]"           # add TenSEAL for the encrypted (CKKS) backend
pip install -e ".[ui]"           # add Streamlit + TenSEAL for the demo UI
```

Python 3.9+ is required. The core engine has no dependencies; TenSEAL is needed
only for the CKKS backend, and Streamlit only for the UI.

## Quick start

### From a config file (no code)

```bash
python -m secfuzzy run examples/configs/tipping.json --input service=9,food=9
python -m secfuzzy run examples/configs/tipping.json --input service=9,food=9 --backend ckks
```

### From Python

```python
from secfuzzy.config import load_engine
from secfuzzy.backends.ckks import CKKSBackend

engine = load_engine("examples/configs/tipping.json", CKKSBackend())
tip = engine.infer({"service": 9.0, "food": 9.0})   # client-side result
```

### Demo UI

```bash
python -m streamlit run app.py
```

Upload a JSON config (or pick a sample), set the inputs, and run it. The UI can:

- **Encrypted (CKKS)** + **Show intermediate** — walk the four server stages
  (fuzzify, fire, weight, aggregate), showing the opaque ciphertext the server
  holds next to the value it would take if decrypted, plus the final
  numerator ÷ denominator division done on the client.
- **Show visualizations** — plot each input's membership functions and the
  output response live.
- **Build / edit system** — build a whole fuzzy system in the browser: add or
  remove inputs, membership functions (Gaussian, triangular, trapezoidal,
  sigmoid, with parameters), and rules; watch the graphs and result update; and
  download the system as a JSON config.

Samples include a 4-input patient-triage system, a comfort system that uses
triangular and trapezoidal membership, a sigmoid gate, an all-shapes system that
combines every membership type, and a min t-norm variant.

Note: the encrypted (CKKS) path supports all four membership shapes. Gaussian and
sigmoid map directly to polynomials; triangular and trapezoidal are fit by a
polynomial approximation. All run with zero secure comparisons under the product
t-norm. The approximation degree is tunable (`--degree`): higher degree tracks the
sharp corners of triangular/trapezoidal shapes more closely at the cost of more
multiplicative depth. The default is adaptive — degree 14 for systems with up to
two antecedents per rule (fast ring 16384), degree 7 for deeper rule bases (still
ring 16384); pass `--degree 14` on a 3-antecedent system to force the near-exact
path on ring 32768. `CKKSBackend.for_params(degree, max_antecedents)` sizes the
modulus chain to the circuit automatically. The min t-norm and Mamdani aggregation need a secure
minimum/maximum and currently run in plaintext; securing them is future work.

## Configuration format

A fuzzy system is a JSON (or YAML) file:

```json
{
  "type": "sugeno",
  "tnorm": "product",
  "input_domains": {"service": [0, 10], "food": [0, 10]},
  "variables": {
    "service": {
      "poor": {"type": "gaussian", "center": 0, "sigma": 2},
      "good": {"type": "gaussian", "center": 5, "sigma": 2}
    }
  },
  "rules": [{"if": [["service", "poor"]], "then": 5.0}]
}
```

Membership functions: `gaussian`, `triangular`, `trapezoidal`, `sigmoid`.
Inference types: `sugeno` (encrypted and plaintext) and `mamdani` (plaintext).

## Project layout

```
src/secfuzzy/        the package (engine, variables, rules, config, backends)
examples/            worked examples and JSON configs
benchmarks/          CKKS benchmark harness
figures/             reproducible figure and diagram scripts
tests/               pytest suite
app.py               Streamlit demo UI
```

## How it works

The engine is written only in terms of abstract backend operations, so the same
pipeline runs under any backend. Zero-order Sugeno with the product t-norm maps
entirely onto CKKS addition, multiplication, and polynomial evaluation: every
membership shape (Gaussian, sigmoid, triangular, trapezoidal) is evaluated as a
polynomial, firing strengths are products, aggregation is a sum, and the only
division is performed by the client after decryption. This needs **no secure
comparison**. The min t-norm and Mamdani aggregation need a secure
minimum/maximum — a SWIFT-style or function-secret-sharing protocol — and are
left as future work, with their cost quantified. See `ARCHITECTURE.md` for
details.

## Testing

```bash
pip install pytest
pytest -q
```

CKKS tests are skipped automatically when TenSEAL is not installed.

## Code metadata (SoftwareX)

| | |
|---|---|
| Current code version | v0.19.1 |
| Permanent link to code/repository | https://github.com/tajmilur098/secfuzzy |
| Legal code license | MIT |
| Code versioning system | git |
| Software languages / tools | Python 3.9+; TenSEAL; NumPy; Matplotlib; Streamlit |
| Dependencies | none for the core; TenSEAL for CKKS; Streamlit for the UI |
| Developer documentation | README.md, ARCHITECTURE.md |
| Support email | tajmilur@cse.kuet.ac.bd |

## License

MIT — see `LICENSE.txt`.

## Related work

PrivDNFIS (AAAI 2025) — private inference for deep neuro-fuzzy systems.
SWIFT (IEEE TIFS 2025) — secure ReLU / max-pooling primitives.
Simpful, scikit-fuzzy — plaintext fuzzy inference libraries.
TenSEAL, OpenFHE — homomorphic-encryption libraries.
