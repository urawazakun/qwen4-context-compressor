import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _sub in ("engine", "compressor", "training"):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import os, sys, csv, json, time, random, zipfile, hashlib, ctypes
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
try:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
except Exception:
    pass

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

DATA_DIR = os.environ.get("QWEN4_DATA_DIR", "./data")
TRAIN_JSONL = os.environ.get("QWEN4_TRAIN_JSONL", os.path.join(DATA_DIR, "mega60k", "mega_train_60k.jsonl"))
OUT_JSONL = os.path.join(DATA_DIR, "blind_diverse_eval.jsonl")
CACHE_DIR = os.path.join(DATA_DIR, "hf_blind_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

SEED = 42
PER_GROUP = 10


def norm_key(s: str) -> str:
    return " ".join((s or "").strip().lower().split())


def load_train_hashes() -> tuple[set[str], set[str]]:
    q_set, c_set = set(), set()
    if not os.path.exists(TRAIN_JSONL):
        print(f"[BLIND] WARNING: TRAIN_JSONL not found at {TRAIN_JSONL}; deduplication against training data is SKIPPED! Set QWEN4_TRAIN_JSONL to enforce strict dedup.", flush=True)
        return q_set, c_set
    with open(TRAIN_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            q = norm_key(d.get("question", ""))
            c = norm_key(d.get("context", ""))[:160]
            if q:
                q_set.add(hashlib.md5(q.encode("utf-8")).hexdigest())
            if c:
                c_set.add(hashlib.md5(c.encode("utf-8")).hexdigest())
    return q_set, c_set


def is_clean(item: dict, q_hashes: set[str], c_hashes: set[str], min_ctx: int = 200, max_ctx: int = 3800) -> bool:
    ctx = (item.get("context") or "").strip()
    q = (item.get("question") or "").strip()
    a = (item.get("answer") or "").strip()
    if not ctx or not q or not a:
        return False
    if not (min_ctx <= len(ctx) <= max_ctx):
        return False
    if not (1 <= len(a) <= 220):
        return False
    qh = hashlib.md5(norm_key(q).encode("utf-8")).hexdigest()
    ch = hashlib.md5(norm_key(ctx)[:160].encode("utf-8")).hexdigest()
    if qh in q_hashes or ch in c_hashes:
        return False
    return True


def sample_group(cands: list[dict], group: str, source: str, q_hashes: set[str], c_hashes: set[str],
                 min_ctx: int = 200, max_ctx: int = 3800, n: int = PER_GROUP, dedup_q: bool = True) -> list[dict]:
    rng = random.Random(SEED + sum(ord(ch) for ch in group))
    rng.shuffle(cands)
    picked = []
    seen_q = set()
    seen_c = set()
    for it in cands:
        if not is_clean(it, q_hashes, c_hashes, min_ctx=min_ctx, max_ctx=max_ctx):
            continue
        qk = norm_key(it["question"])
        ck = norm_key(it["context"])[:180]
        if dedup_q and qk in seen_q:
            continue
        if ck in seen_c:
            continue
        seen_q.add(qk)
        seen_c.add(ck)
        picked.append({
            "group": group,
            "source": source,
            "context": it["context"].strip(),
            "question": it["question"].strip(),
            "answer": it["answer"].strip(),
        })
        if len(picked) >= n:
            break
    return picked


def fetch_babilong(q_hashes, c_hashes):
    cands = []
    for sub in ("qa2", "qa3"):
        p = hf_hub_download("RMT-team/babilong", f"data/{sub}/1k.json", repo_type="dataset", cache_dir=CACHE_DIR)
        rows = json.load(open(p, "r", encoding="utf-8"))
        if isinstance(rows, dict):
            rows = list(rows.values())[0]
        for r in rows:
            ctx = r.get("input", "")
            q = r.get("question", "")
            a = r.get("target", "")
            if isinstance(a, list):
                a = a[0] if a else ""
            cands.append({"context": str(ctx), "question": str(q), "answer": str(a)})
    return sample_group(cands, "babilong_1k", "RMT-team/babilong (qa2/qa3 1k)", q_hashes, c_hashes, min_ctx=400, max_ctx=4500)


def fetch_jp_jemhop(q_hashes, c_hashes):
    p = hf_hub_download("llm-jp/llm-jp-longbench-JEMHop", "jemhop_with_context.csv", repo_type="dataset", cache_dir=CACHE_DIR)
    cands = []
    csv.field_size_limit(min(sys.maxsize, 10_000_000))
    with open(p, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            ctx = r.get("context") or ""
            q = r.get("question") or ""
            a = r.get("answer") or ""
            if a.startswith("[") and a.endswith("]"):
                try:
                    parsed = json.loads(a.replace("'", '"'))
                    if isinstance(parsed, list) and parsed:
                        a = str(parsed[0])
                except Exception:
                    pass
            cands.append({"context": str(ctx), "question": str(q), "answer": str(a)})
    picked = sample_group(cands, "jp_jemhop", "llm-jp/llm-jp-longbench-JEMHop", q_hashes, c_hashes, min_ctx=200, max_ctx=3500)
    if len(picked) < PER_GROUP:
        picked = sample_group(cands, "jp_jemhop", "llm-jp/llm-jp-longbench-JEMHop", q_hashes, c_hashes, min_ctx=200, max_ctx=6000)
    return picked


def fetch_pubmed(q_hashes, c_hashes):
    p = hf_hub_download("qiaojin/PubMedQA", "pqa_labeled/train-00000-of-00001.parquet", repo_type="dataset", cache_dir=CACHE_DIR)
    rows = pq.read_table(p).to_pylist()
    cands = []
    for r in rows:
        ctx_obj = r.get("context", {})
        if isinstance(ctx_obj, dict):
            labels = ctx_obj.get("labels", [])
            texts = ctx_obj.get("contexts", [])
            ctx = "\n".join(f"[{lb}] {tx}" for lb, tx in zip(labels, texts)) if labels else "\n".join(texts)
        else:
            ctx = str(ctx_obj)
        q = str(r.get("question", ""))
        dec = str(r.get("final_decision", "")).strip()
        long_a = str(r.get("long_answer", "")).strip()
        first_sent = long_a.split(". ")[0].strip()
        if len(first_sent) > 160:
            first_sent = first_sent[:160].rsplit(" ", 1)[0]
        ans = f"{dec}. {first_sent}" if first_sent else dec
        cands.append({"context": ctx, "question": q + " (Answer yes, no, or maybe and briefly state why.)", "answer": ans})
    return sample_group(cands, "pubmed_bio", "qiaojin/PubMedQA (pqa_labeled)", q_hashes, c_hashes, min_ctx=400, max_ctx=3800)


def fetch_tatqa(q_hashes, c_hashes):
    p = hf_hub_download("next-tat/TAT-QA", "tatqa_dataset_dev.json", repo_type="dataset", cache_dir=CACHE_DIR)
    data = json.load(open(p, "r", encoding="utf-8"))
    cands = []
    for doc in data:
        table = doc.get("table", {}).get("table", [])
        table_txt = "\n".join(" | ".join(str(c) for c in row) for row in table)
        paras = [pr.get("text", "") for pr in doc.get("paragraphs", [])]
        ctx = "Table:\n" + table_txt + "\n\nNotes:\n" + "\n".join(paras)
        for qobj in doc.get("questions", []):
            q = str(qobj.get("question", ""))
            ans = qobj.get("answer", "")
            scale = str(qobj.get("scale", "") or "").strip()
            ans = ", ".join(str(x) for x in ans) if isinstance(ans, list) else str(ans)
            if scale:
                ans = f"{ans} {scale}".strip()
            cands.append({"context": ctx, "question": q, "answer": ans})
    return sample_group(cands, "tatqa_fin", "next-tat/TAT-QA (dev)", q_hashes, c_hashes, min_ctx=300, max_ctx=3800)


def fetch_contract_nli(q_hashes, c_hashes):
    p = hf_hub_download("kiddothe2b/contract-nli", "contract_nli.zip", repo_type="dataset", cache_dir=CACHE_DIR)
    cands = []
    with zipfile.ZipFile(p, "r") as zf:
        for line in zf.read("contract_nli_v1.jsonl").decode("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if str(r.get("subset", "")).lower() == "train":
                continue
            prem = str(r.get("premise", "")).strip()
            hyp = str(r.get("hypothesis", "")).strip()
            lbl = str(r.get("label", "")).strip()
            if prem and hyp and lbl:
                q = f"Based on the NDA contract excerpt above, is the following statement entailment, contradiction, or neutral?\nStatement: {hyp}"
                cands.append({"context": prem, "question": q, "answer": lbl})
    return sample_group(cands, "legal_nda", "kiddothe2b/contract-nli (test/dev)", q_hashes, c_hashes, min_ctx=250, max_ctx=4200, dedup_q=False)


def fetch_longbench(q_hashes, c_hashes):
    p = hf_hub_download("zai-org/LongBench", "data.zip", repo_type="dataset", cache_dir=CACHE_DIR)
    out = []
    with zipfile.ZipFile(p, "r") as zf:
        names = zf.namelist()
        # 1) sci_qasper (scientific papers, pick shortest <= 14500 chars)
        m = next((n for n in names if n.endswith("/qasper.jsonl") or n == "qasper.jsonl"), None)
        if m:
            cands = []
            for line in zf.read(m).decode("utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                ans_list = r.get("answers", [])
                ans = str(ans_list[0]).strip() if isinstance(ans_list, list) and ans_list else str(ans_list).strip()
                cands.append({"context": str(r.get("context", "")), "question": str(r.get("input", "")).strip(), "answer": ans})
            out.extend(sample_group(cands, "sci_qasper", "zai-org/LongBench (qasper)", q_hashes, c_hashes, min_ctx=500, max_ctx=14500))

        # 2) code_lcc (source code completion: take immediate tail 3600 chars before completion point)
        m = next((n for n in names if n.endswith("/lcc.jsonl") or n == "lcc.jsonl"), None)
        if m:
            cands = []
            for line in zf.read(m).decode("utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                ctx_full = str(r.get("context", ""))
                ctx_tail = ctx_full[-3600:] if len(ctx_full) > 3600 else ctx_full
                ans_list = r.get("answers", [])
                ans = str(ans_list[0]).strip() if isinstance(ans_list, list) and ans_list else str(ans_list).strip()
                if ans:
                    cands.append({
                        "context": ctx_tail,
                        "question": "Complete the next single line of code immediately following the snippet above. Output only the code line.",
                        "answer": ans,
                    })
            out.extend(sample_group(cands, "code_lcc", "zai-org/LongBench (lcc)", q_hashes, c_hashes, min_ctx=400, max_ctx=3800, dedup_q=False))

        # 3) fic_multifield (diverse English articles/reports/stories)
        m = next((n for n in names if n.endswith("/multifieldqa_en.jsonl") or n == "multifieldqa_en.jsonl"), None)
        if m:
            cands = []
            for line in zf.read(m).decode("utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                ans_list = r.get("answers", [])
                ans = str(ans_list[0]).strip() if isinstance(ans_list, list) and ans_list else str(ans_list).strip()
                cands.append({"context": str(r.get("context", "")), "question": str(r.get("input", "")).strip(), "answer": ans})
            out.extend(sample_group(cands, "fic_multifield", "zai-org/LongBench (multifieldqa_en)", q_hashes, c_hashes, min_ctx=400, max_ctx=9500))
    return out


def main():
    t0 = time.time()
    print("[BLIND] Loading training hashes for strict deduplication...", flush=True)
    q_hashes, c_hashes = load_train_hashes()
    print(f"[BLIND] Indexed {len(q_hashes)} train questions, {len(c_hashes)} train contexts.", flush=True)

    all_items = []
    fetchers = [
        ("babilong_1k", fetch_babilong),
        ("jp_jemhop", fetch_jp_jemhop),
        ("pubmed_bio", fetch_pubmed),
        ("tatqa_fin", fetch_tatqa),
        ("legal_nda", fetch_contract_nli),
        ("longbench_3", fetch_longbench),
    ]
    for name, fn in fetchers:
        try:
            items = fn(q_hashes, c_hashes)
            print(f"[BLIND] {name}: collected {len(items)} items", flush=True)
            all_items.extend(items)
        except Exception as e:
            print(f"[BLIND] WARN {name} failed: {e}", flush=True)

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for it in all_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    from collections import defaultdict
    by_g = defaultdict(list)
    for it in all_items:
        by_g[it["group"]].append(len(it["context"]))
    print(f"\n=== BLIND DIVERSE EVAL SUITE ({len(all_items)} items, {time.time()-t0:.1f}s) ===", flush=True)
    for g, lens in by_g.items():
        lens_s = sorted(lens)
        med = lens_s[len(lens_s) // 2]
        print(f"  {g:16s}: n={len(lens):2d} | ctx_chars min={lens_s[0]:5d} med={med:5d} max={lens_s[-1]:5d}", flush=True)
    print(f"Saved -> {OUT_JSONL}", flush=True)


if __name__ == "__main__":
    main()
