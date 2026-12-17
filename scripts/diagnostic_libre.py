"""Diagnostic temporaire : motifs de rejet du fournisseur libre, en parallele, en CI."""
import collections, sys, zlib, concurrent.futures as cf
sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import build_site_fmp as bsf
from quantbench.data import libre

uni = libre.screener(["NASDAQ", "NYSE", "TSX", "TSXV"])
syms = sorted(s for s in uni if zlib.crc32(s.encode()) % 50 == 0)
print("titres dans le shard 0/50 :", len(syms), flush=True)

def un(sym):
    try:
        sr = libre.completer_screener(uni[sym], libre.profile(sym))
        rec, row = bsf.build_one(sym, sr, with_news=False, with_pdf=False)
        if rec is None:
            return sym, "REJET", (row or {}).get("__rejet__") or [str(row)[:100]]
        return sym, "OK", None
    except Exception as e:
        return sym, "EXC", [f"{type(e).__name__}: {str(e)[:140]}"]

with cf.ThreadPoolExecutor(max_workers=12) as ex:
    res = list(ex.map(un, syms))
c = collections.Counter()
for sym, st, m in res:
    if st != "OK":
        c[(st, " | ".join(m or [])[:150])] += 1
print("OK:", sum(r[1] == "OK" for r in res), "rejets:", sum(r[1] != "OK" for r in res))
for (st, m), n in c.most_common(15):
    print(f"{n:4} {st} {m}")
