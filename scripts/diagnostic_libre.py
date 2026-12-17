"""Diagnostic temporaire : pourquoi le fournisseur libre rejette-t-il des titres en CI ?"""
import collections, sys, traceback
sys.path.insert(0, ".")
from quantbench.data import libre

uni = libre.screener(["NASDAQ", "NYSE", "TSX", "TSXV"])
syms = sorted(uni)[:12] + ["AAPL", "MSFT", "JPM", "SCR.TO", "AW.V", "RY.TO"]
erreurs = collections.Counter()
for s in syms:
    for nom, appel in (("statements", lambda: libre.statements(s)),
                       ("profile", lambda: libre.profile(s)),
                       ("history", lambda: libre.history_ohlcv(s))):
        try:
            r = appel()
            vide = (not r) if nom != "statements" else (not r["income"] and not r["balance"])
            if vide:
                erreurs[(nom, "vide")] += 1
            else:
                erreurs[(nom, "ok")] += 1
        except Exception as e:
            erreurs[(nom, type(e).__name__ + ": " + str(e)[:100])] += 1
for k, v in sorted(erreurs.items()):
    print(v, k)
