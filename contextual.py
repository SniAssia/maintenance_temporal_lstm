"""Text-only contextual encoding; no outcome or planned workload fields."""
import hashlib, json, re, os, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sap import string, norm
from text_encoder import TextEncoder, MINILM

FIELDS = [
    ("operation", "description"),
    ("ordre", "ot_description"),
    ("poste technique", "location"),
    ("centre", "center"),
    ("type ordre", "order_type"),
    ("type activite", "work_type"),
]
# Remove explicit time quantities, not equipment identifiers or bare numbers.
TIME = re.compile(r"(?<![\w])\d+(?:[.,]\d+)?\s*(?:h(?:eures?|res?|rs?)?|min(?:ute)?s?|mn|j(?:ours?)?)(?!\w)", re.I)
CLOCK = re.compile(r"(?<!\w)\d{1,3}\s*h\s*\d{1,2}(?!\w)", re.I)

def clean_text(value):
    return norm(TIME.sub(" ", CLOCK.sub(" ", str(value))))

def sanitized_frame(d):
    d = d.copy()
    for name in ("description", "ot_description"):
        d[name] = string(d[name]).map(clean_text)
    return d

def contextual_texts(d, mode):
    if mode == "description":
        return string(d.description).map(clean_text).replace("", "__missing__")
    if mode != "context":
        raise ValueError(mode)
    parts = []
    for label, col in FIELDS:
        values = string(d[col]).map(clean_text if col in ("description","ot_description") else norm)
        parts.append(label + ": " + values.replace("", "inconnu"))
    result = parts[0]
    for part in parts[1:]:
        result = result.str.cat(part, sep=" | ")
    return result

def embeddings(train_text, all_text, mode, kind, threads, cache, out, dimensions=32):
    """Reuse unique-vector matrix only for matching text, encoder and settings."""
    import importlib.metadata as md
    all_text = np.asarray(all_text, dtype=str)
    unique, inverse = np.unique(all_text, return_inverse=True)
    h = hashlib.sha256()
    for t in unique:
        h.update(t.encode("utf-8")); h.update(b"\0")
    versions = {}
    for package in ("sentence-transformers", "transformers", "torch", "scikit-learn"):
        try: versions[package] = md.version(package)
        except md.PackageNotFoundError: pass
    meta = dict(schema=1, kind=kind, model=MINILM, mode=mode, max_seq_length=128,
                normalization="l2", versions=versions, texts_sha256=h.hexdigest(),
                unique_count=len(unique), requested_dimensions=dimensions)
    if kind == "lsa":
        # Fit-dependent model; avoid reusing LSA across different training splits.
        th = hashlib.sha256()
        for t in train_text:
            th.update(str(t).encode()); th.update(b"\0")
        meta["train_sha256"] = th.hexdigest()
    key = hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    cache = Path(cache); cache.mkdir(parents=True,exist_ok=True)
    f = cache / (key + ".npz")
    hit=False
    enc = TextEncoder(kind, dimensions, MINILM, threads)
    # MiniLM is frozen and its saved configuration can be recreated without loading
    # weights on cache hits. LSA must fit so that its fitted state is exportable.
    if kind == "lsa": enc.fit(train_text)
    if f.exists():
        try:
            with np.load(f,allow_pickle=False) as archive:
                stored = json.loads(str(archive["metadata"].item()))
                v = archive["vectors"]
            expected = 384 if kind == "minilm" else enc.dimensions
            if stored != meta or v.shape != (len(unique),expected) or v.dtype != np.float32 or not np.isfinite(v).all():
                raise ValueError("cache mismatch")
            if kind == "minilm" and not np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-3):
                raise ValueError("invalid vector normalization")
            hit=True
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            hit=False
    if not hit:
        if kind == "minilm": enc.fit(train_text)
        v = enc.transform(unique)
        if not np.isfinite(v).all(): raise ValueError("non-finite embeddings")
        with tempfile.NamedTemporaryFile(dir=cache,suffix=".npz",delete=False) as tmp:
            temp=Path(tmp.name)
            try:
                np.savez_compressed(tmp,vectors=v,metadata=np.array(json.dumps(meta,sort_keys=True)))
                tmp.flush()
            except BaseException:
                temp.unlink(missing_ok=True)
                raise
        os.replace(temp,f)
    enc.dimensions=int(v.shape[1])
    enc.save(Path(out)/f"encoder_{mode}.joblib")
    meta.update(cache_key=key,cache_hit=hit,dimensions=enc.dimensions,rows=len(all_text))
    print(f"{mode}: {len(unique)} unique texts, {len(all_text)} rows, {v.shape[1]} dimensions, cache_hit={hit}",flush=True)
    return v[inverse],meta
