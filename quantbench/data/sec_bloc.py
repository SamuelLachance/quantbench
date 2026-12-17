"""Historique long des societes americaines, lu dans l'archive en bloc de la SEC.

Yahoo ne publie que quatre exercices. `companyfacts.zip` contient tous les comptes
XBRL deposes a la SEC, gratuitement et sans limite de debit : UN telechargement par
build. On n'en retient que les rapports annuels 10-K en dollars (comptes US-GAAP), aux
noms de champs du moteur. Ces exercices COMPLETENT ceux de Yahoo, sans les remplacer.
"""

import json
import zipfile
from datetime import date

import requests

from . import edgar

ARCHIVE = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
TICKERS = "https://www.sec.gov/files/company_tickers_exchange.json"
EXERCICES = 8

# Champ du moteur -> etiquettes US-GAAP, par ordre de preference.
FLUX = {
    "income": {
        "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                    "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax",
                    "RevenuesNetOfInterestExpense"),
        "costOfRevenue": ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"),
        "grossProfit": ("GrossProfit",),
        "operatingIncome": ("OperatingIncomeLoss",),
        "sellingGeneralAndAdministrativeExpenses": (
            "SellingGeneralAndAdministrativeExpense",),
        "netIncome": ("NetIncomeLoss", "ProfitLoss"),
        "incomeBeforeTax": (
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItems"
            "NoncontrollingInterest",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAnd"
            "IncomeLossFromEquityMethodInvestments"),
        "incomeTaxExpense": ("IncomeTaxExpenseBenefit",),
        "interestExpense": ("InterestExpense", "InterestExpenseDebt",
                            "InterestExpenseNonoperating"),
        "weightedAverageShsOutDil": ("WeightedAverageNumberOfDilutedSharesOutstanding",),
        "weightedAverageShsOut": ("WeightedAverageNumberOfSharesOutstandingBasic",),
    },
    "cashflow": {
        "operatingCashFlow": (
            "NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
        "capitalExpenditure": ("PaymentsToAcquirePropertyPlantAndEquipment",
                               "PaymentsToAcquireProductiveAssets"),
        "depreciationAndAmortization": ("DepreciationDepletionAndAmortization",
                                        "DepreciationAmortizationAndAccretionNet",
                                        "DepreciationAndAmortization"),
        "commonDividendsPaid": ("PaymentsOfDividendsCommonStock", "PaymentsOfDividends"),
    },
}
BILAN = {
    "totalAssets": ("Assets",),
    "totalCurrentAssets": ("AssetsCurrent",),
    "totalCurrentLiabilities": ("LiabilitiesCurrent",),
    "propertyPlantEquipmentNet": ("PropertyPlantAndEquipmentNet",),
    "netReceivables": ("AccountsReceivableNetCurrent", "ReceivablesNetCurrent"),
    "inventory": ("InventoryNet",),
    "retainedEarnings": ("RetainedEarningsAccumulatedDeficit",),
    "totalStockholdersEquity": ("StockholdersEquity",),
    "minorityInterest": ("MinorityInterest",),
    "totalLiabilities": ("Liabilities",),
    "cashAndCashEquivalents": ("CashAndCashEquivalentsAtCarryingValue",
                               "CashCashEquivalentsRestrictedCashAndRestrictedCash"
                               "Equivalents"),
    "goodwill": ("Goodwill",),
    "longTermDebt": ("LongTermDebtNoncurrent", "LongTermDebt"),
    "shortTermDebt": ("DebtCurrent", "LongTermDebtCurrent", "ShortTermBorrowings"),
}
_SORTIES = ("capitalExpenditure", "commonDividendsPaid")     # positives a la SEC


def _serie(gaap, etiquettes, flux, jusqu_a=None, depots=None):
    """{date de cloture: valeur} ; la premiere etiquette renseignee gagne, date par date."""
    out = {}
    for e in etiquettes:
        vus = {}
        for unite, faits in ((gaap.get(e) or {}).get("units") or {}).items():
            if unite not in ("USD", "shares"):
                continue
            for f in faits:
                if not str(f.get("form", "")).startswith("10-K") or f.get("val") is None:
                    continue
                if jusqu_a and f.get("filed", "9999") > jusqu_a:
                    continue                        # pas encore public a cette date
                if flux:
                    if not f.get("start"):
                        continue
                    jours = (date.fromisoformat(f["end"]) - date.fromisoformat(f["start"])).days
                    if not 350 <= jours <= 380:
                        continue
                if depots is not None and f.get("filed"):
                    depots[f["end"]] = min(f["filed"], depots.get(f["end"], "9999"))
                # Un chiffre retraite depuis remplace l'ancien : dernier depot.
                if f["end"] not in vus or f.get("filed", "") >= vus[f["end"]][0]:
                    vus[f["end"]] = (f.get("filed", ""), float(f["val"]))
        for fin, (_, v) in vus.items():
            out.setdefault(fin, v)
    return out


def etats_depuis_faits(faits, jusqu_a=None):
    """{income, balance, cashflow} indexes par annee de cloture, en dollars.

    `jusqu_a` ne lit que les depots faits a cette date : les comptes tels qu'ils etaient
    connus, sans les retraitements ulterieurs."""
    gaap = (faits.get("facts") or {}).get("us-gaap") or {}
    depots = {}
    s = {k: {c: _serie(gaap, e, True, jusqu_a, depots if c == "netIncome" else None)
             for c, e in m.items()} for k, m in FLUX.items()}
    s["balance"] = {c: _serie(gaap, e, False, jusqu_a) for c, e in BILAN.items()}
    # Une cloture annuelle porte A LA FOIS un resultat annuel et un bilan : les bilans
    # trimestriels repris dans un 10-K n'en sont pas.
    fins = sorted(set(s["income"]["netIncome"]) & set(s["balance"]["totalAssets"]),
                  reverse=True)[:EXERCICES]
    out = {"income": {}, "balance": {}, "cashflow": {}}
    for fin in fins:
        an = int(fin[:4])
        if an in out["income"]:
            continue
        for k in out:
            ligne = {c: v[fin] for c, v in s[k].items() if fin in v}
            ligne.update(fiscalYear=str(an), date=fin, reportedCurrency="USD",
                         filingDate=depots.get(fin))
            out[k][an] = ligne
        b = out["balance"][an]
        if "totalLiabilities" not in b and "totalStockholdersEquity" in b:
            b["totalLiabilities"] = (b["totalAssets"] - b["totalStockholdersEquity"]
                                     - b.get("minorityInterest", 0.0))
        if "longTermDebt" in b or "shortTermDebt" in b:
            b["totalDebt"] = b.get("longTermDebt", 0.0) + b.get("shortTermDebt", 0.0)
        for c in _SORTIES:
            if c in out["cashflow"][an]:
                out["cashflow"][an][c] = -abs(out["cashflow"][an][c])
    return out


def completer(entree, sec, limite=6, tolerance=0.05):
    """Ajoute aux comptes de Yahoo les exercices PLUS ANCIENS de la SEC.

    Garde : les deux sources doivent decrire la meme societe. Sur un exercice commun,
    l'actif et le resultat net doivent concorder ; sinon rien n'est ajoute."""
    inc, bal = entree["income"], entree["balance"]
    if not inc or not bal or not sec or inc[max(inc)].get("reportedCurrency") != "USD":
        return entree
    communs = [a for a in bal if a in sec["balance"] and bal[a].get("totalAssets")]
    proche = lambda x, y, e: x is not None and y is not None and abs(x - y) <= tolerance * e
    if not any(proche(bal[a]["totalAssets"], sec["balance"][a]["totalAssets"],
                      abs(bal[a]["totalAssets"]))
               and proche((inc.get(a) or {}).get("netIncome"),
                          sec["income"][a].get("netIncome"), abs(bal[a]["totalAssets"]))
               for a in communs):
        return entree
    premier = min(inc)
    for a in sorted((a for a in sec["income"] if a < premier), reverse=True):
        if len(inc) >= limite or a != min(inc) - 1:
            break                                      # jamais de trou dans la serie
        for k in ("income", "balance", "cashflow"):
            entree[k][a] = dict(sec[k][a], source="SEC")
    return entree


def construire(sortie, archive="companyfacts.zip", jusqu_a=None, en_plus=None):
    """Telecharge l'archive et ecrit {ticker Yahoo: {cik, etats}}.

    `en_plus` {ticker: cik} ajoute des societes absentes de la liste courante : les
    radiees, dont la SEC conserve les comptes."""
    r = requests.get(TICKERS, headers=edgar._UA, timeout=60)
    r.raise_for_status()
    j = r.json()
    i, t = j["fields"].index("cik"), j["fields"].index("ticker")
    par_cik = {}
    for x in j["data"]:
        par_cik.setdefault(int(x[i]), []).append(str(x[t]).replace(".", "-"))
    for ticker, cik in (en_plus or {}).items():
        if ticker not in par_cik.setdefault(int(cik), []):
            par_cik[int(cik)].append(ticker)
    with requests.get(ARCHIVE, headers=edgar._UA, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(archive, "wb") as f:
            for bloc in r.iter_content(1 << 20):
                f.write(bloc)
    out, profondeur = {}, {}
    with zipfile.ZipFile(archive) as z:
        noms = set(z.namelist())
        for cik, tickers in par_cik.items():
            nom = f"CIK{cik:010d}.json"
            e = (etats_depuis_faits(json.loads(z.read(nom)), jusqu_a) if nom in noms
                 else {"income": {}, "balance": {}, "cashflow": {}})
            n = len(e["income"])
            profondeur[n] = profondeur.get(n, 0) + 1
            for s in tickers:                  # le CIK sert aux liens, meme sans 10-K
                out[s] = {"cik": cik, **e}
    with open(sortie, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"SEC : {len(out)} tickers ; societes par nombre d'exercices "
          f"{dict(sorted(profondeur.items()))}")


if __name__ == "__main__":
    import sys
    construire(sys.argv[1])
