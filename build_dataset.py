#!/usr/bin/env python3
"""
build_dataset.py - construct the ISR code-grounding benchmark from CodeSearchNet.

Pulls the Python split, strips each function's OWN docstring out of its evidence
(so the claim can't leak), chunks the body into <=5 spans of <=240 chars, and pairs
each grounded claim with three tiers of distractor evidence:
  T1  random function from a different repo
  T2  different function from the same repo
  T3  nearest function by BM25 over code tokens (same-topic hard negative)

Writes:
  code_isr.jsonl          {claim, spans, supported, id}
  code_isr_sidecar.jsonl  {id, tier, supported, repo, func, path}

Requires:  pip install datasets rank_bm25 numpy
Deterministic given SEED. The committed JSONLs are the canonical artifact used for
the published numbers; re-running reconstructs a dataset of the same form (exact rows
depend on the upstream CodeSearchNet snapshot and library versions).
"""
import ast, re, json, random, hashlib
import numpy as np
from collections import defaultdict, Counter

N_CLAIMS  = 400
POOL_SIZE = 30000
CAP_SPANS = 5
MAX_CHARS = 240
MIN_LINES = 3
SEED      = 0
OUT_MAIN, OUT_SIDE = "code_isr.jsonl", "code_isr_sidecar.jsonl"
F_CODE, F_DOC, F_REPO, F_NAME, F_PATH = (
    "func_code_string", "func_documentation_string", "repository_name", "func_name", "func_path_in_repository")

def strip_docstring(src):
    src = src.strip()
    try:
        mod = ast.parse(src)
        for node in ast.walk(mod):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                b = node.body
                if (b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant)
                        and isinstance(b[0].value.value, str)):
                    b.pop(0)
                    if not b: node.body = [ast.Pass()]
                break
        return ast.unparse(mod)
    except Exception:
        return re.sub(r'(""".*?"""|\'\'\'.*?\'\'\')', '', src, count=1, flags=re.DOTALL).strip()

def chunk_code(src, cap=CAP_SPANS, mx=MAX_CHARS):
    spans, cur = [], ""
    for line in src.splitlines():
        line = line.rstrip()
        if not line.strip(): continue
        while len(line) > mx:
            piece, line = line[:mx], line[mx:]
            if cur: spans.append(cur); cur = ""
            spans.append(piece)
            if len(spans) >= cap: return spans[:cap]
        if len(cur) + len(line) + 1 <= mx:
            cur = (cur + "\n" + line) if cur else line
        else:
            if cur: spans.append(cur)
            cur = line
        if len(spans) >= cap: return spans[:cap]
    if cur and len(spans) < cap: spans.append(cur)
    return spans[:cap]

def first_sentence(doc):
    doc = " ".join(doc.strip().split())
    m = re.search(r'(.+?[.!?])(\s|$)', doc)
    return (m.group(1) if m else doc).strip()

def is_test(name, path):
    n = (name or "").lower(); p = (path or "").lower()
    return n.startswith("test") or n.startswith("_test") or "/test" in p or p.startswith("test")

def toks(s):
    return re.findall(r"[A-Za-z_][A-Za-z_0-9]*", s.lower())

def main():
    from datasets import load_dataset
    from rank_bm25 import BM25Okapi
    rng = random.Random(SEED)
    print("loading CodeSearchNet python (parquet mirror)...")
    try:
        ds = load_dataset("claudios/code_search_net", "python", split="train")
    except Exception as e:
        print("  claudios mirror failed, falling back to official:", repr(e)[:160])
        ds = load_dataset("code-search-net/code_search_net", "python", split="train")
    ds = ds.shuffle(seed=SEED).select(range(min(len(ds), 80000)))

    print("filtering candidate pool...")
    pool, seen = [], set()
    for ex in ds:
        if len(pool) >= POOL_SIZE: break
        doc = (ex.get(F_DOC) or "").strip(); code = ex.get(F_CODE) or ""
        name, path, repo = ex.get(F_NAME) or "", ex.get(F_PATH) or "", ex.get(F_REPO) or ""
        if is_test(name, path) or len(doc.split()) < 4: continue
        stripped = strip_docstring(code)
        if len([l for l in stripped.splitlines() if l.strip()]) < MIN_LINES: continue
        h = hashlib.md5(stripped.encode("utf-8", "ignore")).hexdigest()
        if h in seen: continue
        claim = first_sentence(doc)
        if len(claim) < 12: continue
        seen.add(h)
        pool.append(dict(code=stripped, claim=claim, repo=repo, name=name, path=path))
    print(f"  pool size: {len(pool):,}")

    print("indexing for distractor tiers...")
    bm25 = BM25Okapi([toks(p["code"]) for p in pool])
    by_repo = defaultdict(list)
    for i, p in enumerate(pool): by_repo[p["repo"]].append(i)

    print("assembling rows...")
    gold_idx = rng.sample(range(len(pool)), min(N_CLAIMS, len(pool)))
    main_rows, side_rows, rid = [], [], 0
    for gi in gold_idx:
        g = pool[gi]; gold_spans = chunk_code(g["code"])
        if not gold_spans: continue
        main_rows.append({"claim": g["claim"], "spans": gold_spans, "supported": True, "id": rid})
        side_rows.append({"id": rid, "tier": "gold", "supported": True,
                          "repo": g["repo"], "func": g["name"], "path": g["path"]})
        rid += 1
        t1 = None
        for _ in range(50):
            j = rng.randrange(len(pool))
            if pool[j]["repo"] != g["repo"]: t1 = j; break
        same = [j for j in by_repo[g["repo"]] if j != gi]
        t2 = rng.choice(same) if same else None
        order = np.argsort(bm25.get_scores(toks(g["code"])))[::-1]
        t3 = next((int(j) for j in order if j != gi), None)
        for tier, di in (("T1", t1), ("T2", t2), ("T3", t3)):
            if di is None: continue
            d = pool[di]; d_spans = chunk_code(d["code"])
            if not d_spans: continue
            main_rows.append({"claim": g["claim"], "spans": d_spans, "supported": False, "id": rid})
            side_rows.append({"id": rid, "tier": tier, "supported": False,
                              "repo": d["repo"], "func": d["name"], "path": d["path"],
                              "claim_from_func": g["name"]})
            rid += 1

    with open(OUT_MAIN, "w") as f:
        for r in main_rows: f.write(json.dumps(r) + "\n")
    with open(OUT_SIDE, "w") as f:
        for r in side_rows: f.write(json.dumps(r) + "\n")
    print(f"\nwrote {OUT_MAIN} + {OUT_SIDE}: {len(main_rows)} rows, tiers {dict(Counter(s['tier'] for s in side_rows))}")

if __name__ == "__main__":
    main()
