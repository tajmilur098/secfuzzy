"""SecFuzzy demo UI (Streamlit) — config-driven, with a full interactive builder.

Run from the repo root:
    pip install -e ".[ui]"
    python -m streamlit run app.py

Features:
  * Upload a JSON config or pick a sample; set inputs; get the output.
  * Build / edit the whole system in the UI: add or remove inputs, membership
    functions (any type, with parameters), and rules; download the config.
  * Encrypted (CKKS) mode with a per-step ciphertext pipeline.
  * Live visualization of membership functions and the output response.
"""
import copy
import json
import os
import sys

_r = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [p for p in (_r, os.path.join(_r, "src")) if p not in sys.path]

import streamlit as st  # noqa: E402

from secfuzzy import PlaintextBackend  # noqa: E402
from secfuzzy import builder as B  # noqa: E402
from secfuzzy import viz  # noqa: E402
from secfuzzy.config import build_engine  # noqa: E402

try:
    from secfuzzy.backends.ckks import CKKSBackend, _HAVE_TENSEAL
except Exception:  # noqa: BLE001
    _HAVE_TENSEAL = False

_rerun = getattr(st, "rerun", None) or getattr(st, "experimental_rerun")

CFG_DIR = os.path.join(_r, "examples", "configs")
SAMPLES = {
    "Tipping (2 inputs, Gaussian)": "tipping.json",
    "Clinical risk (2 inputs, Gaussian)": "clinical_risk.json",
    "Patient triage (4 inputs, Gaussian)": "patient_triage.json",
    "Comfort (triangular / trapezoidal)": "comfort.json",
    "Comfort (min t-norm, plaintext)": "comfort_min.json",
    "Sigmoid gate (2 inputs, sigmoid)": "sigmoid_gate.json",
    "All shapes (3 inputs, every MF)": "all_shapes.json",
}


@st.cache_resource
def get_ckks(degree, max_ant):
    return CKKSBackend.for_params(degree=degree, max_antecedents=max_ant)


def hex_preview(ciphertext, n: int = 24):
    raw = ciphertext.serialize()
    return raw[:n].hex(), len(raw)


def compute_stages(backend, engine, inputs):
    lifted = {k: backend.encrypt(v) for k, v in inputs.items()}
    rule_mems, firing = [], []
    for rule in engine.rulebase:
        mems, degrees = [], []
        for var, label in rule.antecedents:
            ct = engine.variables[var].sets[label].eval(
                backend, lifted[var], domain=engine.variables[var].domain)
            mems.append((f"{var} is {label}", ct))
            degrees.append(ct)
        rule_mems.append(mems)
        w = degrees[0]
        for d in degrees[1:]:
            w = backend.mul(w, d) if engine.tnorm == "product" else backend.minimum(w, d)
        firing.append(w)
    weighted, num, den = [], backend.const(0.0), backend.const(0.0)
    for rule, w in zip(engine.rulebase, firing):
        wt = backend.mul(w, backend.const(rule.consequent))
        weighted.append(wt)
        num = backend.add(num, wt)
        den = backend.add(den, w)
    return rule_mems, firing, weighted, num, den


def stage_col(col, title, rep_ct, backend, note=""):
    """Compact pipeline stage rendered inside a column."""
    with col.container(border=True):
        hx, size = hex_preview(rep_ct)
        st.markdown(f"**{title}**")
        st.metric("client view", f"{backend.reveal(rep_ct):.3f}")
        st.caption(f"\U0001F512 {size/1024:.0f} KB{(' · ' + note) if note else ''}")
        st.code(hx + " …", language=None)


def _mf_param_editor(s):
    keys = list(B.default_params(s["type"]).keys())
    if set(s.get("params", {}).keys()) != set(keys):  # type changed -> reset params
        s["params"] = B.default_params(s["type"])
    pcols = st.columns([1] * len(keys) + [len(keys)])
    for i, k in enumerate(keys):
        s["params"][k] = pcols[i].number_input(f"{s['label']} · {k}",
                                                value=float(s["params"][k]), key=f"s{s['_id']}p{k}")


def render_builder(seed_config) -> dict:
    ss = st.session_state
    top = st.columns([3, 2])
    if top[0].button("↺ Load the selected sample / upload into the builder"):
        ss.model = B.model_from_config(seed_config)
        _rerun()
    if "model" not in ss:
        ss.model = B.model_from_config(seed_config)
    model = ss.model
    model["tnorm"] = top[1].selectbox("t-norm", ["product", "min"],
                                      index=0 if model.get("tnorm", "product") == "product" else 1)

    st.markdown("#### Inputs")
    if st.button("➕ Add input"):
        model["variables"].append({"_id": B.next_id(model), "name": f"input{len(model['variables'])+1}",
                                   "domain": [0.0, 10.0],
                                   "sets": [{"_id": B.next_id(model), "label": "low", "type": "gaussian",
                                             "params": B.default_params("gaussian")}]})
        _rerun()
    for v in list(model["variables"]):
        with st.expander(f"Input: {v['name']}  ({len(v['sets'])} membership functions)"):
            r = st.columns([3, 2, 3, 4, 6])
            v["name"] = r[0].text_input("name", value=v["name"], key=f"v{v['_id']}n")
            v["domain"][0] = r[1].number_input("min", value=float(v["domain"][0]), key=f"v{v['_id']}lo")
            v["domain"][1] = r[2].number_input("max", value=float(v["domain"][1]), key=f"v{v['_id']}hi")
            if r[3].button("Delete input", key=f"v{v['_id']}del"):
                model["variables"].remove(v)
                _rerun()
            for s in list(v["sets"]):
                rr = st.columns([3, 3, 2, 6])
                s["label"] = rr[0].text_input("label", value=s["label"], key=f"s{s['_id']}l")
                s["type"] = rr[1].selectbox("type", B.MF_TYPES, index=B.MF_TYPES.index(s["type"]),
                                            key=f"s{s['_id']}t")
                if rr[2].button("✕", key=f"s{s['_id']}del"):
                    v["sets"].remove(s)
                    _rerun()
                _mf_param_editor(s)
            if st.button("+ Add membership function", key=f"v{v['_id']}addmf"):
                v["sets"].append({"_id": B.next_id(model), "label": "new", "type": "gaussian",
                                  "params": B.default_params("gaussian")})
                _rerun()

    st.markdown("#### Rules")
    var_names = [v["name"] for v in model["variables"]]
    set_map = {v["name"]: [s["label"] for s in v["sets"]] for v in model["variables"]}
    if st.button("➕ Add rule") and var_names:
        model["rules"].append({"_id": B.next_id(model),
                               "antecedents": [{"_id": B.next_id(model), "var": var_names[0],
                                                "set": (set_map[var_names[0]] or ["low"])[0]}], "then": 0.0})
        _rerun()
    for ri, rule in enumerate(list(model["rules"])):
        with st.expander(f"Rule {ri+1}"):
            for a in list(rule["antecedents"]):
                ac = st.columns([3, 3, 2, 6])
                if var_names:
                    vi = var_names.index(a["var"]) if a["var"] in var_names else 0
                    a["var"] = ac[0].selectbox("IF", var_names, index=vi, key=f"a{a['_id']}v")
                labs = set_map.get(a["var"], [])
                if labs:
                    li = labs.index(a["set"]) if a["set"] in labs else 0
                    a["set"] = ac[1].selectbox("is", labs, index=li, key=f"a{a['_id']}s")
                if ac[2].button("✕", key=f"a{a['_id']}del"):
                    rule["antecedents"].remove(a)
                    _rerun()
                        # THEN output on its own line
            tcol = st.columns([3, 7])
            rule["then"] = tcol[0].number_input("THEN output =", value=float(rule["then"]), key=f"r{rule['_id']}then")

            # + antecedent and Delete rule together on the last row
            b = st.columns([3, 3, 6])
            if b[0].button("+ antecedent", key=f"r{rule['_id']}adda") and var_names:
                rule["antecedents"].append({"_id": B.next_id(model), "var": var_names[0],
                                            "set": (set_map[var_names[0]] or ["low"])[0]})
                _rerun()
            if b[1].button("Delete rule", key=f"r{rule['_id']}del"):
                model["rules"].remove(rule)
                _rerun()

    cfg = B.config_from_model(model)
    st.download_button("⬇ Download this system as JSON", json.dumps(cfg, indent=2),
                       file_name="fuzzy_config.json", mime="application/json")
    return cfg


# ---------------- UI ----------------
_COMPACT_CSS = """
<style>
/* Narrow, mobile-like column with tight spacing and larger text */
.block-container {max-width: 600px; padding-top: 1.4rem; padding-bottom: 2rem;}
div[data-testid="stVerticalBlock"] {gap: 0.45rem;}
div[data-testid="stHorizontalBlock"] {gap: 0.5rem;}
div[data-testid="stElementContainer"] {margin-bottom: 0 !important;}
div[data-testid="stWidgetLabel"] {margin-bottom: 1px;}
div[data-testid="stWidgetLabel"] p {font-size: 13px;}
input, textarea {font-size: 16px !important;}
div[data-baseweb="select"] div {font-size: 16px !important;}
.stButton > button {font-size: 15px; padding: 0.25rem 0.7rem;}
details summary {font-size: 16px;}
h1 {font-size: 28px;}
h4 {font-size: 18px; margin-bottom: 0.2rem;}
table.sf {width:100%; border-collapse:collapse; font-size:15px; margin:0.3rem 0;}
table.sf th, table.sf td {border:1px solid #2b323d; padding:6px 10px; text-align:left; vertical-align:top;}
table.sf th {background:#1c222b; font-weight:600; font-size:13px; letter-spacing:0.02em;}
table.sf td.cv {font-family:'JetBrains Mono',monospace; color:#10b981; font-weight:600; white-space:nowrap;}
table.sf td.sv {font-family:'JetBrains Mono',monospace; color:#9aa4b2; word-break:break-all; font-size:13px;}
table.sf .mt {color:#9aa4b2; font-size:13px;}
table.sf .sz {color:#06b6d4; font-size:12px;}
</style>
"""
st.set_page_config(page_title="SecFuzzy", layout="centered")
st.markdown(_COMPACT_CSS, unsafe_allow_html=True)
st.title("SecFuzzy — Secure Fuzzy Inference")
st.caption("Build or upload a fuzzy system, set inputs, and run it on encrypted data. The server never sees your input.")

with st.sidebar:
    st.header("1. Fuzzy system")
    uploaded = st.file_uploader("Upload a JSON config", type=["json"])
    sample = st.selectbox("…or use a sample", list(SAMPLES.keys()))
    build_mode = st.toggle("Build / edit system", value=False)
    st.markdown("---")
    st.header("2. Run options")
    encrypted = st.toggle("Encrypted (CKKS)", value=True)
    high_acc = st.toggle("High accuracy", value=False,
                         help="Degree-14 approximation. 2-input systems already use it on ring 16384; "
                              "a 3-antecedent system (all_shapes) moves to ring 32768 for near-exact "
                              "output (slower).")
    show_intermediate = st.toggle("Show encrypted pipeline", value=True)
    show_viz = st.toggle("Show visualizations", value=True)
    if not _HAVE_TENSEAL:
        st.warning("TenSEAL not installed — encrypted mode unavailable. Run `pip install tenseal`.")

# Load seed config
if uploaded is not None:
    try:
        seed_config = json.loads(uploaded.getvalue().decode("utf-8"))
        source = uploaded.name
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not parse the uploaded JSON: {e}")
        st.stop()
else:
    with open(os.path.join(CFG_DIR, SAMPLES[sample]), "r", encoding="utf-8") as f:
        seed_config = json.load(f)
    source = SAMPLES[sample]

# Builder (optional) produces the active config
if build_mode:
    st.subheader("Build / edit the fuzzy system")
    config = render_builder(seed_config)
    source = "builder"
else:
    config = seed_config

kind = str(config.get("type", "sugeno")).lower()
domains = config.get("input_domains", {})
var_names = list(config.get("variables", {}).keys())
piecewise = B.uses_piecewise_membership(config)

st.caption(f"**Source:** `{source}` · **Type:** {kind} · "
           f"**Inputs:** {', '.join(var_names) or '(none)'} · **Rules:** {len(config.get('rules', []))}")

if not var_names or not config.get("rules"):
    st.info("Add at least one input (with membership functions) and one rule to run the system.")
    st.stop()

max_ant = max((len(r["if"]) for r in config.get("rules", [])), default=2)
# Highest polynomial degree that stays on the fast ring (16384) for this system;
# High accuracy forces degree 14 (a 3-antecedent system then moves to ring 32768).
DEGREE = 14 if (high_acc or max_ant <= 2) else 7

# ---- Inputs (left) and Result (right) side by side ----
left, right = st.columns([1, 2], gap="large")

with left:
    st.markdown("**2. Input**")
    inputs = {}
    for var in var_names:
        lo, hi = domains.get(var, [0.0, 10.0])
        lo, hi = float(lo), float(hi)
        step = max(round((hi - lo) / 500, 3), 0.001)
        inputs[var] = st.slider(var, lo, hi, (lo + hi) / 2, step, key=f"in_{var}")

try:
    plain_out = build_engine(config, PlaintextBackend()).infer(inputs)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not run the fuzzy system: {e}")
    st.stop()

can_encrypt = encrypted and _HAVE_TENSEAL and B.encryptable(config)

with right:
    st.markdown("**3. Result**")
    if can_encrypt:
        backend = get_ckks(DEGREE, max_ant)
        engine = build_engine(config, backend)
        rule_mems, firing, weighted, num, den = compute_stages(backend, engine, inputs)
        nv, dv = backend.reveal(num), backend.reveal(den)
        enc_out = nv / dv if dv != 0 else float("nan")
        st.markdown(
            "<table class='sf'>"
            f"<tr><td>Encrypted Output</td><td class='cv'>{enc_out:.3f}</td></tr>"
            f"<tr><td>Plain Output</td><td class='cv'>{plain_out:.3f}</td></tr>"
            f"<tr><td>Error</td><td class='cv'>{enc_out - plain_out:+.3f}</td></tr>"
            "</table>",
            unsafe_allow_html=True)
    else:
        st.metric("Output (plaintext)", f"{plain_out:.3f}")
        if encrypted and not _HAVE_TENSEAL:
            st.caption("Install TenSEAL to run the encrypted pipeline.")
        elif encrypted and kind != "sugeno":
            st.caption("Encrypted mode supports zero-order Sugeno; this Mamdani system runs in plaintext.")
        elif encrypted and str(config.get("tnorm", "product")).lower() == "min":
            st.caption("Encrypted mode needs the product t-norm; the min t-norm needs secure "
                       "comparison (future work). Plaintext shown.")

# ---- Encrypted pipeline: one compact row ----
if can_encrypt and show_intermediate:
    st.markdown("**Server-side pipeline** — the server holds only ciphertext and has no secret key; "
                "'client view' is the value if decrypted.")
    fire_vals = [backend.reveal(w) for w in firing]
    rr = max(range(len(firing)), key=lambda i: fire_vals[i])
    total_mems = sum(len(mm) for mm in rule_mems)

    def _pipe_row(step, rep_ct, meta):
        cv = backend.reveal(rep_ct)
        hx, size = hex_preview(rep_ct)
        return (f"<tr><td><b>{step}</b></td>"
                f"<td><span class='mt'>{meta}</span>"
                f"<br><span class='sz'>\U0001F512 {size/1024:.0f} KB</span></td>"
                f"<td class='sv'>{hx} …</td>"
                f"<td class='cv'>{cv:.3f}</td></tr>")

    rows_html = ""
    rows_html += _pipe_row("1. Fuzzify", rule_mems[rr][0][1],
                           f"{total_mems} MFs · {rule_mems[rr][0][0]}")
    rows_html += _pipe_row("2. Fire", firing[rr], f"rule {rr+1}/{len(firing)} · product")
    rows_html += _pipe_row("3. Weight", weighted[rr],
                           f"c = {engine.rulebase.rules[rr].consequent}")
    agg_hx, agg_sz = hex_preview(num)
    rows_html += (f"<tr><td><b>4. Aggregate</b></td>"
                  f"<td><span class='mt'>num = {nv:.2f} &amp; den = {dv:.2f}</span>"
                  f"<br><span class='mt'>send(num &amp; den)</span>"
                  f"<br><span class='sz'>\U0001F512 {agg_sz/1024:.0f} KB</span></td>"
                  f"<td class='sv'>{agg_hx} …</td>"
                  f"<td class='cv'>{enc_out:.3f}</td></tr>")

    st.markdown(
        "<table class='sf pipe'><colgroup><col style='width:20%'><col style='width:30%'>"
        "<col style='width:35%'><col style='width:15%'></colgroup>"
        "<tr><th>Inference Steps</th><th>Meta Data</th><th>Server View (Encrypted)</th>"
        "<th>Decrypted</th></tr>"
        + rows_html + "</table>",
        unsafe_allow_html=True)

# ---- Visualizations: compact ----
if show_viz:
    st.markdown("**4. Visualization**")
    try:
        st.pyplot(viz.plot_memberships(config, approx=DEGREE if can_encrypt else None))
    except Exception as e:  # noqa: BLE001
        st.warning(f"Could not plot memberships: {e}")
    vcols = st.columns(2)
    with vcols[0]:
        sweep = st.selectbox("Response — sweep input", var_names, key="sweep")
        try:
            st.pyplot(viz.plot_output_response(config, inputs, sweep))
        except Exception as e:  # noqa: BLE001
            st.warning(f"Could not plot response: {e}")
    if len(var_names) >= 2:
        with vcols[1]:
            sc = st.columns(2)
            xv = sc[0].selectbox("Surface X", var_names, index=0, key="sx")
            yv = sc[1].selectbox("Surface Y", var_names, index=1, key="sy")
            if xv != yv:
                try:
                    st.pyplot(viz.plot_output_surface(config, xv, yv, inputs))
                except Exception as e:  # noqa: BLE001
                    st.warning(f"Could not plot surface: {e}")
