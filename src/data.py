import json, os, hashlib
import numpy as np
from .tokenizer import train_tokenizer, load_tokenizer, sep_id, tokenizer_is_valid

SCHEMA = 2  # bump when pack()/build_stream() or the on-disk format changes

def iter_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

def _hash_file(p):
    if not os.path.exists(p):
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

def tokenizer_hash(proc):
    return _hash_file(os.path.join(proc, "tokenizer.json"))

def fingerprint(dcfg, proc):
    h = hashlib.sha256()
    h.update(json.dumps({k: dcfg.get(k) for k in sorted(dcfg)}, sort_keys=True).encode())
    h.update(str(SCHEMA).encode())
    th = tokenizer_hash(proc)
    if th:
        h.update(th.encode())
    rh = _hash_file(os.path.join(dcfg["raw_dir"], "wiki.jsonl"))
    if rh:
        h.update(rh.encode())
    return h.hexdigest()[:16]

def _arrays_match_metadata(proc, meta):
    try:
        for split, expected_rows in (("train", meta.get("n_train")), ("val", meta.get("n_val"))):
            ids = np.load(os.path.join(proc, split + "_ids.npy"), mmap_mode="r")
            mask = np.load(os.path.join(proc, split + "_mask.npy"), mmap_mode="r")
            if ids.ndim != 2 or ids.shape != mask.shape:
                return False
            if ids.shape != (expected_rows, meta["seq_len"]):
                return False
            if ids.dtype.kind not in "iu" or mask.dtype.kind != "f":
                return False
    except (OSError, ValueError, TypeError, KeyError):
        return False
    return True


def validate_prepared_artifact(proc, expected_seq_len=None, expected_vocab=None):
    meta_p = os.path.join(proc, "meta.json")
    try:
        with open(meta_p, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError, TypeError):
        return False
    if meta.get("schema") != SCHEMA:
        return False
    if expected_seq_len is not None and meta.get("seq_len") != expected_seq_len:
        return False
    if expected_vocab is not None and meta.get("vocab_size") != expected_vocab:
        return False
    if meta.get("tokenizer") != tokenizer_hash(proc):
        return False
    if not isinstance(meta.get("fingerprint"), str) or not meta["fingerprint"]:
        return False
    if not tokenizer_is_valid(os.path.join(proc, "tokenizer.json"), meta.get("vocab_size")):
        return False
    return _arrays_match_metadata(proc, meta)


def validate(proc, dcfg):
    if not validate_prepared_artifact(
        proc,
        expected_seq_len=dcfg["seq_len"],
        expected_vocab=dcfg.get("vocab", 32768),
    ):
        return False
    try:
        with open(os.path.join(proc, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError, TypeError):
        return False
    return meta.get("fingerprint") == fingerprint(dcfg, proc)

def download_wikipedia(path_jsonl, path_sample, target_bytes, sample_bytes):
    from datasets import load_dataset
    ds = None
    for c in ("20231101.en", "20231101.en-simple", "20231101.en-100", "20231001.en", "20230501.en", "en"):
        try:
            ds = load_dataset("wikimedia/wikipedia", c, split="train", streaming=True)
            print("[data] using wiki config " + c, flush=True)
            break
        except Exception as e:
            print("[data] config " + c + " failed: " + str(e)[:80], flush=True)
    if ds is None:
        raise RuntimeError("no wikipedia config worked")
    total = 0; samp = 0; n = 0
    with open(path_jsonl, "w", encoding="utf-8") as fj, open(path_sample, "w", encoding="utf-8") as fs:
        for ex in ds:
            t = (ex.get("text") or "").strip()
            if len(t) < 80:
                continue
            fj.write(json.dumps(t, ensure_ascii=False) + "\n")
            if samp < sample_bytes:
                fs.write(t + "\n"); samp += len(t)
            total += len(t); n += 1
            if total >= target_bytes:
                break
    return n, total

def build_stream(tok, docs, sep):
    ids = []; flags = []
    for d in docs:
        ids.append(sep); flags.append(True)
        e = tok.encode(d, add_special_tokens=False).ids
        ids.extend(e); flags.extend([False] * len(e))
    return ids, flags

def pack(ids, flags, L):
    n = len(ids) // L
    arr = np.array(ids[:n * L], dtype=np.int32).reshape(n, L)
    sf = np.array(flags[:n * L], dtype=bool).reshape(-1)
    flat = sf
    prev = flat.copy(); prev[1:] = flat[:-1]
    valid = (~flat) & (~prev)
    mask = valid.reshape(n, L).astype(np.float32)
    mask[:, 0] = 0.0
    return arr, mask

def pack_single_doc(docs, tok, sep, L):
    rows = []
    masks = []
    for d in docs:
        t = d if isinstance(d, str) else (d.get("text") or "")
        t = t.strip()
        e = tok.encode(t, add_special_tokens=False).ids
        for start in range(0, len(e), L - 1):
            chunk = e[start:start + L - 1]
            if not chunk:
                continue
            rows.append([sep] + chunk + [sep] * (L - 1 - len(chunk)))
            masks.append([0.0] + [1.0] * len(chunk) + [0.0] * (L - 1 - len(chunk)))
    return np.array(rows, dtype=np.int32), np.array(masks, dtype=np.float32)

def write_tokenizer_sample(raw_jsonl, sample_path, target_bytes):
    written = 0
    with open(sample_path, "w", encoding="utf-8") as handle:
        for text in iter_jsonl(raw_jsonl):
            if not isinstance(text, str) or not text:
                continue
            handle.write(text + "\n")
            written += len(text.encode("utf-8"))
            if written >= target_bytes:
                break
    if written == 0:
        raise RuntimeError("raw corpus contained no tokenizer training text")
    return written


def prepare(dcfg):
    raw = dcfg["raw_dir"]; proc = dcfg["proc_dir"]
    os.makedirs(raw, exist_ok=True); os.makedirs(proc, exist_ok=True)
    jsonl = os.path.join(raw, "wiki.jsonl")
    sample = os.path.join(raw, "wiki_sample.txt")
    tokp = os.path.join(proc, "tokenizer.json")
    meta_p = os.path.join(proc, "meta.json")
    L = dcfg["seq_len"]; V = dcfg.get("vocab", 32768)
    if not os.path.exists(jsonl) or os.path.getsize(jsonl) < dcfg.get("min_bytes", 1_000_000):
        n, total = download_wikipedia(jsonl, sample, dcfg.get("target_bytes", 120_000_000), dcfg.get("sample_bytes", 60_000_000))
        print("[data] downloaded %d docs, %.1fMB wiki" % (n, total / 1e6), flush=True)
    if not os.path.exists(sample) or os.path.getsize(sample) == 0:
        target = dcfg.get("tokenizer_sample_bytes", dcfg.get("sample_bytes", 60_000_000))
        written = write_tokenizer_sample(jsonl, sample, target)
        print("[data] rebuilt %.1fMB tokenizer sample" % (written / 1e6), flush=True)
    if not tokenizer_is_valid(tokp, V):
        print("[data] training complete ByteLevel BPE tokenizer ...", flush=True)
        train_tokenizer(sample, V, tokp)
    tok = load_tokenizer(tokp)
    s = sep_id(tok)
    docs = list(iter_jsonl(jsonl))
    n_val = max(1, int(len(docs) * dcfg.get("val_frac", 0.02)))
    tr, va = docs[:-n_val], docs[-n_val:]
    print("[data] packing train=%d val=%d docs, L=%d" % (len(tr), len(va), L), flush=True)
    if dcfg.get("packing", "multi") == "single":
        tr_ids_arr, tr_mask = pack_single_doc(tr, tok, s, L)
        va_ids_arr, va_mask = pack_single_doc(va, tok, s, L)
    else:
        tr_ids, tr_fl = build_stream(tok, tr, s)
        va_ids, va_fl = build_stream(tok, va, s)
        tr_ids_arr, tr_mask = pack(tr_ids, tr_fl, L)
        va_ids_arr, va_mask = pack(va_ids, va_fl, L)
    np.save(os.path.join(proc, "train_ids.npy"), tr_ids_arr)
    np.save(os.path.join(proc, "train_mask.npy"), tr_mask)
    np.save(os.path.join(proc, "val_ids.npy"), va_ids_arr)
    np.save(os.path.join(proc, "val_mask.npy"), va_mask)
    meta = dict(vocab_size=tok.get_vocab_size(), sep_id=s, seq_len=L,
                n_train=tr_ids_arr.shape[0], n_val=va_ids_arr.shape[0],
                fingerprint=fingerprint(dcfg, proc), schema=SCHEMA,
                tokenizer=tokenizer_hash(proc), raw=_hash_file(jsonl))
    json.dump(meta, open(meta_p, "w"))
    print("[data] packed train=%s val=%s vocab=%s sep_id=%s fp=%s" % (tr_ids_arr.shape, va_ids_arr.shape, meta["vocab_size"], s, meta["fingerprint"]), flush=True)
    return meta
