"""Fournisseur de donnees GRATUIT : remplace l'API payante FMP pour le site.

Ce module expose la MEME interface que `fmp` — memes noms de fonctions, memes formes
de donnees, memes champs — si bien que toute la chaine aval (normalisation, routage,
risque, forensique, validation) reste inchangee. Aucune cle, aucun abonnement.

Sources, toutes publiques :
  univers              Nasdaq Trader (NASDAQ, NYSE, AMEX, Cboe) et annuaire TMX (TSX, TSXV)
  etats financiers     Yahoo Finance via yfinance, renommes aux champs FMP
  profil, cours,       Yahoo Finance via yfinance (secteur, industrie, capitalisation,
  beta, devise                                    beta, cours, devise des etats)
  historique           API chart de Yahoo (cours ajustes et volumes quotidiens)
  nouvelles            Yahoo Finance via yfinance
  taux de change       API chart de Yahoo (market.fx_to_usd)

Limites connues, a afficher et a mesurer :
  * Aucun titre OTC. Yahoo ne fournit pas les comptes des titres OTC (0 titre sur 14
    tires au hasard parmi 8 298), et aucune liste OTC gratuite n'est exploitable.
  * Quatre a cinq exercices d'etats, au lieu de six : c'est la profondeur de Yahoo.
  * Aucune liste de societes radiees : la validation historique ne peut pas corriger
    le biais du survivant tant qu'une source gratuite ne la fournit pas.
"""

import csv
import datetime as _dt
import functools
import io
import re

import requests

from . import fmp as _fmp
from . import market as _market

_TIMEOUT = 30
_UA = {"User-Agent": "QuantBench/1.0 (+https://github.com/SamuelLachance/quantbench)"}

NASDAQ_TRADER = "https://www.nasdaqtrader.com/dynamic/symdir/"
TMX_DIRECTORY = "https://www.tsx.com/json/company-directory/search/{bourse}/{lettre}"
_LETTRES = "abcdefghijklmnopqrstuvwxyz"

# Code de bourse de la liste « otherlisted » de Nasdaq Trader -> nom de place.
_AUTRES_BOURSES = {"A": "AMEX", "N": "NYSE", "P": "NYSEARCA", "Z": "CBOE", "V": "IEX"}
_BOURSES_CANADA = ("TSX", "TSXV")
_SUFFIXE = {"TSX": ".TO", "TSXV": ".V"}
_DEVISE_PAR_BOURSE = {"TSX": "CAD", "TSXV": "CAD"}

# Champs FMP -> libelles Yahoo possibles, par ordre de preference.
_MAP_INC = {
    "revenue": ("Total Revenue", "Operating Revenue"),
    "costOfRevenue": ("Cost Of Revenue",),
    "grossProfit": ("Gross Profit",),
    "operatingIncome": ("Operating Income", "EBIT"),
    "sellingGeneralAndAdministrativeExpenses": (
        "Selling General And Administration", "Selling General And Administrative"),
    "netIncome": ("Net Income", "Net Income Common Stockholders"),
    "weightedAverageShsOutDil": ("Diluted Average Shares",),
    "weightedAverageShsOut": ("Basic Average Shares",),
    "incomeBeforeTax": ("Pretax Income",),
    "interestExpense": ("Interest Expense",),
}
_MAP_BAL = {
    "totalAssets": ("Total Assets",),
    "totalCurrentAssets": ("Current Assets",),
    "totalCurrentLiabilities": ("Current Liabilities",),
    "propertyPlantEquipmentNet": ("Net PPE",),
    "netReceivables": ("Receivables", "Accounts Receivable"),
    "inventory": ("Inventory",),
    "totalDebt": ("Total Debt",),
    "longTermDebt": ("Long Term Debt",),
    "retainedEarnings": ("Retained Earnings",),
    "totalStockholdersEquity": ("Stockholders Equity", "Common Stock Equity"),
    "totalLiabilities": ("Total Liabilities Net Minority Interest", "Total Liabilities"),
    "preferredStock": ("Preferred Stock",),
    "minorityInterest": ("Minority Interest",),
    "cashAndShortTermInvestments": ("Cash Cash Equivalents And Short Term Investments",),
    "cashAndCashEquivalents": ("Cash And Cash Equivalents", "Cash Financial"),
    "goodwill": ("Goodwill",),
    "intangibleAssets": ("Other Intangible Assets", "Intangible Assets"),
    "goodwillAndIntangibleAssets": ("Goodwill And Other Intangible Assets",),
    "ordinarySharesOutstanding": ("Ordinary Shares Number", "Share Issued"),
    # Dette exigible a douze mois (mur de refinancement, d8). La part de location
    # financiere courante est lue separement, comme dans le format d'origine.
    "shortTermDebt": ("Current Debt",),
    "capitalLeaseObligationsCurrent": ("Current Capital Lease Obligation",),
}
_MAP_CF = {
    "operatingCashFlow": ("Operating Cash Flow",
                          "Cash Flow From Continuing Operating Activities"),
    "capitalExpenditure": ("Capital Expenditure",),
    "depreciationAndAmortization": ("Depreciation And Amortization",
                                    "Depreciation Amortization Depletion", "Depreciation"),
    "commonDividendsPaid": ("Cash Dividends Paid", "Common Stock Dividend Paid"),
    "freeCashFlow": ("Free Cash Flow",),
}


class FournisseurInjoignable(_fmp.FournisseurInjoignable):
    """Transport en echec : ne jamais le confondre avec une absence de donnee."""


# --------------------------------------------------------------------------- #
# Telechargements
# --------------------------------------------------------------------------- #
def _telecharger_texte(url):
    r = requests.get(url, headers=_UA, timeout=_TIMEOUT)
    r.raise_for_status()
    return r.text


def _telecharger_json(url):
    r = requests.get(url, headers=_UA, timeout=_TIMEOUT)
    r.raise_for_status()
    return r.json()


@functools.lru_cache(maxsize=4096)
def _yf(symbole):
    import yfinance as yf
    return yf.Ticker(symbole)


# --------------------------------------------------------------------------- #
# Univers : listes officielles, sans cle
# --------------------------------------------------------------------------- #
def _lire_table(texte, separateur):
    lignes = [ligne for ligne in texte.splitlines()
              if ligne and not ligne.startswith("File Creation")]
    return list(csv.DictReader(io.StringIO("\n".join(lignes)), delimiter=separateur))


def lignes_nasdaq(texte):
    """Titres du fichier nasdaqlisted : NASDAQ. ETF et lignes de test exclus."""
    out = []
    for r in _lire_table(texte, "|"):
        sym = (r.get("Symbol") or "").strip()
        if not sym or r.get("Test Issue") == "Y" or r.get("ETF") == "Y":
            continue
        out.append({"symbol": sym, "name": r.get("Security Name"), "exchange": "NASDAQ"})
    return out


def lignes_autres(texte):
    """Titres du fichier otherlisted : NYSE, AMEX, Cboe... ETF et tests exclus."""
    out = []
    for r in _lire_table(texte, "|"):
        sym = (r.get("ACT Symbol") or "").strip()
        bourse = _AUTRES_BOURSES.get((r.get("Exchange") or "").strip())
        if not sym or not bourse or r.get("Test Issue") == "Y" or r.get("ETF") == "Y":
            continue
        out.append({"symbol": sym, "name": r.get("Security Name"), "exchange": bourse})
    return out


def lignes_tmx(charge, bourse):
    """Une page de l'annuaire TMX (une lettre) -> lignes de la bourse demandee."""
    out = []
    for r in (charge or {}).get("results") or []:
        sym = (r.get("symbol") or "").strip()
        if sym:
            out.append({"symbol": sym, "name": r.get("name"), "exchange": bourse})
    return out


# Lignes de l'annuaire canadien qui ne sont pas des actions ordinaires d'un emetteur
# canadien : fonds negocies (ETF, fonds indiciels), certificats de depot (CDR, qui
# cotent une societe etrangere en dollars canadiens) et lignes couvertes (Hgd/Hedged).
_NON_ORDINAIRE = re.compile(r"\bETF\b|\bFund\b|\bCDR\b|\bHgd\b|\bHedged\b", re.I)


def symbole_yahoo(symbole, bourse):
    """Symbole que Yahoo reconnait : classes separees par un tiret, suffixe canadien."""
    base = symbole.replace(".", "-")
    return base + _SUFFIXE.get(bourse, "")


def _devise_par_suffixe(symbole):
    if symbole.endswith(".TO") or symbole.endswith(".V"):
        return "CAD"
    return "USD"


def univers(exchanges=("NASDAQ", "NYSE", "AMEX", "CBOE", "TSX", "TSXV")):
    """Titres des bourses demandees : {symbole_yahoo: {name, exchange, currency}}.

    Les preferentielles et les derives (bons, droits, unites) sont exclus avec les
    memes regles que pour le fournisseur precedent."""
    demandees = set(exchanges)
    lignes = []
    if "NASDAQ" in demandees:
        lignes += lignes_nasdaq(_telecharger_texte(NASDAQ_TRADER + "nasdaqlisted.txt"))
    if demandees & {"NYSE", "AMEX", "CBOE"}:
        lignes += lignes_autres(_telecharger_texte(NASDAQ_TRADER + "otherlisted.txt"))
    for bourse in _BOURSES_CANADA:
        if bourse in demandees:
            for lettre in _LETTRES:
                lignes += lignes_tmx(_telecharger_json(TMX_DIRECTORY.format(
                    bourse=bourse.lower(), lettre=lettre)), bourse)
    out = {}
    for r in lignes:
        if r["exchange"] not in demandees:
            continue
        sym = symbole_yahoo(r["symbol"], r["exchange"])
        if _fmp._is_preferred(sym, r["name"]) or _fmp._est_un_derive(sym, r["name"]):
            continue
        if r["exchange"] in _BOURSES_CANADA and _NON_ORDINAIRE.search(r["name"] or ""):
            continue
        out.setdefault(sym, {"name": r["name"], "exchange": r["exchange"],
                             "currency": _DEVISE_PAR_BOURSE.get(r["exchange"], "USD")})
    return out


def screener(exchanges=("NASDAQ",)):
    """Meme forme que fmp.screener. Secteur, industrie, cours, capitalisation et beta
    sont completes ensuite par `completer_screener`, a partir du profil."""
    out = {}
    for sym, r in univers(exchanges).items():
        out[sym] = {"name": r["name"], "sector": None, "industry": None, "beta": None,
                    "price": None, "market_cap": None,
                    "country": "CA" if r["currency"] == "CAD" else "US",
                    "currency": r["currency"], "exchange": r["exchange"]}
    return out


def societes_radiees():
    """Aucune source gratuite ne liste les radiations datees : retour vide, et la
    validation historique refuse alors d'ecrire, par construction."""
    return {}


def completer_screener(sr, prof):
    """Complete une ligne d'univers avec le profil Yahoo (secteur, industrie, cours,
    capitalisation, beta). Ne remplace jamais une valeur deja presente."""
    out = dict(sr)
    if not out.get("sector"):
        out["sector"] = prof.get("sector")
    if not out.get("industry"):
        out["industry"] = prof.get("industry")
    if out.get("price") is None:
        out["price"] = prof.get("price")
    if out.get("market_cap") is None:
        out["market_cap"] = prof.get("marketCap")
    if out.get("beta") is None:
        out["beta"] = prof.get("beta")
    return out


# --------------------------------------------------------------------------- #
# Etats financiers, profil
# --------------------------------------------------------------------------- #
def _ligne(df, libelles, colonne):
    for lib in libelles:
        if lib in df.index:
            v = _fmp._num(df.loc[lib, colonne])
            if v is not None and v == v:                      # NaN -> absent
                return v
    return None


def _lignes_annuelles(df, correspondance, limite):
    out = {}
    if df is None or getattr(df, "empty", True):
        return out
    for col in list(df.columns)[:limite]:
        annee = int(col.year)
        ligne = {champ: _ligne(df, libs, col) for champ, libs in correspondance.items()}
        ligne["fiscalYear"] = str(annee)
        ligne["date"] = col.strftime("%Y-%m-%d")
        out[annee] = ligne
    return out


def _completer_lignes(inc, bal):
    """Reconstitue les champs absents d'une source qui ne les publie pas toujours.

    * Dette totale : somme de la dette courante et de la dette long terme, quand Yahoo
      ne publie pas « Total Debt » (fréquent sur les titres canadiens).
    * EBIT économique : résultat avant impôt + charges d'intérêts, la même identité que
      celle que la normalisation applique au résultat opérationnel publié."""
    for annee, ligne in bal.items():
        if ligne.get("totalDebt") is None:
            morceaux = [ligne.get("shortTermDebt"), ligne.get("longTermDebt")]
            if any(m is not None for m in morceaux):
                ligne["totalDebt"] = sum(abs(m) for m in morceaux if m is not None)
    for annee, ligne in inc.items():
        if ligne.get("operatingIncome") is None and ligne.get("incomeBeforeTax") is not None:
            interets = ligne.get("interestExpense")
            ligne["operatingIncome"] = ligne["incomeBeforeTax"] + (abs(interets) if interets else 0.0)


def _devise_des_etats(symbole, t):
    try:
        devise = (t.info or {}).get("financialCurrency")
    except Exception as exc:                                  # noqa: BLE001
        raise FournisseurInjoignable(f"{symbole} : devise indisponible ({exc})") from exc
    return devise or _devise_par_suffixe(symbole)


def statements(symbol, limit=6):
    """Meme contrat que fmp.statements : {income, balance, cashflow} indexes par annee.

    Leve FournisseurInjoignable quand le TRANSPORT echoue ; un vide constate reste un
    vide, et la chaine aval le traite comme une absence de comptes."""
    try:
        t = _yf(symbol)
        inc, bal, cf = t.income_stmt, t.balance_sheet, t.cashflow
    except Exception as exc:                                  # noqa: BLE001
        raise FournisseurInjoignable(f"{symbol} : {type(exc).__name__}: {exc}") from exc
    devise = _devise_des_etats(symbol, t)
    out = {"income": _lignes_annuelles(inc, _MAP_INC, limit),
           "balance": _lignes_annuelles(bal, _MAP_BAL, limit),
           "cashflow": _lignes_annuelles(cf, _MAP_CF, limit)}
    _completer_lignes(out["income"], out["balance"])
    # Nombre d'actions : Yahoo ne publie pas toujours la moyenne ponderee dans le compte
    # de resultat, alors que le bilan porte le nombre d'actions en circulation a la
    # cloture. Sans ce repli, la dilution (d5) serait absente pour une part des titres.
    for annee, row in out["income"].items():
        if row.get("weightedAverageShsOutDil") is None:
            bil = out["balance"].get(annee) or {}
            row["weightedAverageShsOutDil"] = bil.get("ordinarySharesOutstanding")
    for kind in ("income", "balance"):
        for row in out[kind].values():
            row["reportedCurrency"] = devise
    return out


def _info(symbole):
    try:
        return _yf(symbole).info or {}
    except Exception:                                         # noqa: BLE001
        return {}


# Libelles d'industrie Yahoo qui ne portent pas le nom du fournisseur precedent. Les
# reperes sectoriels (valuation/industry_stats.json) sont indexes par ces noms : sans
# cette table, une societe changerait de repere du seul fait de son fournisseur.
_INDUSTRIE_YAHOO_VERS_FMP = {
    "Capital Markets": "Financial - Capital Markets",
    "Credit Services": "Financial - Credit Services",
    "Auto Parts": "Auto - Parts",
    "Metal Fabrication": "Manufacturing - Metal Fabrication",
    "Pollution & Treatment Controls": "Industrial - Pollution & Treatment Controls",
    "Telecom Services": "Telecommunications Services",
    "Specialty Chemicals": "Chemicals - Specialty",
    "Oil & Gas E&P": "Oil & Gas Exploration & Production",
    "Health Information Services": "Medical - Healthcare Information Services",
    "Medical Devices": "Medical - Devices",
    "Electronic Components": "Hardware, Equipment & Parts",
    "Other Precious Metals & Mining": "Other Precious Metals",
    "Other Industrial Metals & Mining": "Industrial Materials",
}


def industrie_fmp(libelle):
    """Libelle d'industrie dans le vocabulaire des reperes (inchange si deja present)."""
    return _INDUSTRIE_YAHOO_VERS_FMP.get(libelle, libelle)


def profile(symbol):
    """Profil au format de fmp.profile, rempli depuis Yahoo. {} si indisponible."""
    i = _info(symbol)
    if not i:
        return {}
    return {"symbol": symbol,
            "companyName": i.get("longName") or i.get("shortName"),
            "currency": i.get("currency"),
            "exchange": i.get("exchange"),
            "sector": i.get("sector"),
            "industry": industrie_fmp(i.get("industry")),
            "country": i.get("country"),
            "description": i.get("longBusinessSummary"),
            "marketCap": i.get("marketCap"),
            "beta": i.get("beta"),
            "price": i.get("currentPrice") or i.get("regularMarketPrice"),
            "financialCurrency": i.get("financialCurrency")}


# --------------------------------------------------------------------------- #
# Cours, volumes, nouvelles, change
# --------------------------------------------------------------------------- #
def _chart_ohlcv(symbole, rng="2y", intervalle="1d"):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbole}"
           f"?range={rng}&interval={intervalle}")
    r = requests.get(url, headers=_UA, timeout=_TIMEOUT)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    stamps = res.get("timestamp") or []
    quote = res["indicators"]["quote"][0]
    adj = ((res["indicators"].get("adjclose") or [{}])[0].get("adjclose")
           or quote.get("close") or [])
    closes, vols = quote.get("close") or [], quote.get("volume") or []
    out = []
    for i, ts in enumerate(stamps):
        adj_i = adj[i] if i < len(adj) else None
        out.append({"date": _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).date().isoformat(),
                    "close": adj_i,
                    "volume": vols[i] if i < len(vols) else None,
                    "close_brut": closes[i] if i < len(closes) else None})
    return out


def history_ohlcv(symbol, days=400):
    """Serie quotidienne ajustee, ancien -> recent : {date, close, volume}."""
    try:
        serie = _chart_ohlcv(symbol, "2y", "1d")
    except Exception:                                         # noqa: BLE001
        return []
    out = [{"date": x["date"], "close": x["close"], "volume": x["volume"]}
           for x in serie if x["close"]]
    return out[-days:] if days else out


def history_closes(symbol, days=400):
    return [x["close"] for x in history_ohlcv(symbol, days)]


volume_dollars_median = _fmp.volume_dollars_median
fx_to_usd = _market.fx_to_usd


def _date_nouvelle(valeur):
    if isinstance(valeur, (int, float)):
        return _dt.datetime.fromtimestamp(valeur, _dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(valeur, str):
        return valeur.replace("T", " ").replace("Z", "")[:19]
    return None


def news(symbol, limit=8):
    """Nouvelles au format de fmp.news : {title, publisher, url, pubDate}."""
    try:
        items = _yf(symbol).news or []
    except Exception:                                         # noqa: BLE001
        return []
    out = []
    for n in items[:limit]:
        c = n.get("content") or n
        out.append({"title": c.get("title"),
                    "publisher": (c.get("provider") or {}).get("displayName")
                                 or c.get("publisher"),
                    "url": (c.get("canonicalUrl") or {}).get("url") or c.get("link"),
                    "pubDate": _date_nouvelle(c.get("pubDate") or c.get("providerPublishTime"))})
    return out


# --------------------------------------------------------------------------- #
# Compatibilite avec l'interface de fmp (aucun appel reseau ni compteur ici)
# --------------------------------------------------------------------------- #
financials_from_fmp = _fmp.financials_from_fmp
fundamentals_from_fmp = _fmp.fundamentals_from_fmp


def octets_consommes():
    return 0


def reinitialiser_les_octets():
    return None
