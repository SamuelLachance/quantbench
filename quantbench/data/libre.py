"""Fournisseur de donnees GRATUIT : remplace l'API payante FMP pour le site.

Ce module expose la MEME interface que `fmp` — memes noms de fonctions, memes formes
de donnees, memes champs — si bien que toute la chaine aval (normalisation, routage,
risque, forensique, validation) reste inchangee. Aucune cle, aucun abonnement.

Sources, toutes publiques :
  univers              screener Yahoo : NASDAQ, NYSE, AMEX, Cboe, gre a gre, TSX, TSXV
  etats financiers     Yahoo Finance via yfinance, renommes aux champs FMP
  profil, cours,       Yahoo Finance via yfinance (secteur, industrie, capitalisation,
  beta, devise                                    beta, cours, devise des etats)
  historique           API chart de Yahoo (cours ajustes et volumes quotidiens)
  nouvelles            Yahoo Finance via yfinance
  taux de change       API chart de Yahoo (market.fx_to_usd)

Limites connues, a afficher et a mesurer :
  * Quatre a cinq exercices d'etats, au lieu de six : c'est la profondeur de Yahoo.
  * Radiations : avis 25-NSE de la SEC, avec la date de depot de l'avis.
"""

import datetime as _dt
import functools
import re
import threading
import time

import requests

from . import edgar as _edgar
from . import fmp as _fmp
from . import market as _market

_TIMEOUT = 30
_UA = {"User-Agent": "QuantBench/1.0 (+https://github.com/SamuelLachance/quantbench)"}


_BOURSES_CANADA = ("TSX", "TSXV")
_SUFFIXE = {"TSX": ".TO", "TSXV": ".V"}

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
_MOTIFS_TRANSITOIRES = ("Invalid Crumb", "401", "429", "Too Many Requests",
                        "Unauthorized", "timed out", "Connection")


_CADENCE = threading.Lock()
_DERNIER_APPEL = [0.0]
_INTERVALLE_YAHOO = 0.15     # secondes entre deux appels yfinance, tous fils confondus


def _attendre_son_tour_yahoo():
    """Espace les appels yfinance : une rafale de milliers d'appels fait bloquer
    l'adresse par Yahoo, qui repond alors « Invalid Crumb » a tous les titres suivants."""
    with _CADENCE:
        attente = _DERNIER_APPEL[0] + _INTERVALLE_YAHOO - time.monotonic()
        if attente > 0:
            time.sleep(attente)
        _DERNIER_APPEL[0] = time.monotonic()


def _avec_relance(appel, essais=4):
    """Relance un appel yfinance quand Yahoo le refuse de facon transitoire.

    Sous charge parallele, Yahoo renvoie parfois un « Invalid Crumb » (401) ou une
    limitation de debit (429) : la reponse suivante est en general bonne."""
    for essai in range(essais):
        try:
            _attendre_son_tour_yahoo()
            return appel()
        except Exception as exc:                              # noqa: BLE001
            transitoire = any(m in str(exc) for m in _MOTIFS_TRANSITOIRES)
            if essai == essais - 1 or not transitoire:
                raise
            time.sleep(1.5 * (2 ** essai))


@functools.lru_cache(maxsize=4096)
def _yf(symbole):
    import yfinance as yf
    return yf.Ticker(symbole)


# --------------------------------------------------------------------------- #
# Univers : listes officielles, sans cle
# --------------------------------------------------------------------------- #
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


# Places Yahoo (region, codes). OID porte une partie des ADR de gre a gre, dont Nestle ;
# yfinance ne la declare pas, d'ou son ajout explicite dans `_requete`.
_PLACES = {"NASDAQ": ("us", ("NMS", "NGM", "NCM")), "NYSE": ("us", ("NYQ",)),
           "AMEX": ("us", ("ASE",)), "CBOE": ("us", ("BTS",)),
           "OTC": ("us", ("PNK", "OQB", "OQX", "OID")),
           "TSX": ("ca", ("TOR",)), "TSXV": ("ca", ("VAN",))}
# Le marche PNK approche a lui seul le plafond : on le lit par tranches de cours.
_TRANCHES = {"PNK": (("lt", ("intradayprice", 0.1)), ("btwn", ("intradayprice", 0.1, 5)),
                     ("gt", ("intradayprice", 5)))}
_PLAFOND_ECRAN = 9000        # au-dela de 10 000 lignes, Yahoo ressert la premiere page


def _requete(region, *filtres):
    from yfinance import EquityQuery as Q
    from yfinance.const import EQUITY_SCREENER_EQ_MAP as champs
    champs["exchange"]["us"].add("OID")
    return Q("and", [Q("eq", ["region", region])] + [Q(op, list(v)) for op, v in filtres])


def _ecran(region, *filtres):
    """Toutes les lignes d'une requete du screener Yahoo, ou une erreur.

    Une pagination incomplete ampute l'univers SANS RIEN CASSER : on compare donc le
    nombre de lignes distinctes au total annonce, et on refuse un ecart."""
    import yfinance as yf
    q, out, depart, total = _requete(region, *filtres), {}, 0, 1
    while depart < total:
        r = _avec_relance(lambda: yf.screen(q, size=250, offset=depart,
                                            sortField="ticker", sortAsc=True))
        total, lignes = r.get("total") or 0, r.get("quotes") or []
        if total > _PLAFOND_ECRAN:
            raise FournisseurInjoignable(f"screener : {total} lignes, requete a decouper")
        if not lignes:
            break
        out.update({x["symbol"]: x for x in lignes})
        depart += len(lignes)
    if len(out) < 0.98 * total:
        raise FournisseurInjoignable(f"screener : {len(out)} lignes lues sur {total}")
    return out


def univers(exchanges=tuple(_PLACES)):
    """Actions cotees : {symbole: {name, exchange, currency, price, market_cap}}."""
    out = {}
    for bourse in exchanges:
        region, codes = _PLACES[bourse]
        for code in codes:
            lignes = {}
            for tranche in _TRANCHES.get(code, (None,)):
                lignes.update(_ecran(region, ("eq", ("exchange", code)),
                                     *([tranche] if tranche else [])))
            for sym, x in lignes.items():
                nom = x.get("longName") or x.get("shortName") or ""
                if x.get("quoteType") != "EQUITY" or _fmp._is_preferred(sym, nom) \
                        or _fmp._est_un_derive(sym, nom):
                    continue
                if bourse in _BOURSES_CANADA and _NON_ORDINAIRE.search(nom):
                    continue
                out.setdefault(sym, {"name": nom, "exchange": bourse,
                                     "currency": x.get("currency"),
                                     "price": _fmp._num(x.get("regularMarketPrice")),
                                     "market_cap": _fmp._num(x.get("marketCap"))})
    return out


def classement(regions=("us", "ca")):
    """{symbole: (secteur, industrie)}, lu en bloc : une requete par industrie."""
    from yfinance.const import EQUITY_SCREENER_EQ_MAP as champs
    out = {}
    for secteur, industries in champs["industry"].items():
        for ind in industries:
            for region in regions:
                for sym in _ecran(region, ("eq", ("industry", ind))):
                    out[sym] = (secteur, industrie_fmp(ind))
    return out


def screener(exchanges=("NASDAQ",)):
    """Meme contrat que fmp.screener, en quelques centaines d'appels pour tout l'univers.

    Le beta n'y figure pas : `completer_screener` le lit sur le profil du titre."""
    classes = classement()
    uni = {}
    for sym, r in univers(exchanges).items():
        secteur, industrie = classes.get(sym, (None, None))
        uni[sym] = {**r, "sector": secteur, "industry": industrie, "beta": None,
                    "country": None}
    return _fmp._garder_la_ligne_principale(uni)


SEC_INDEX = "https://www.sec.gov/Archives/edgar/full-index/{annee}/QTR{trimestre}/form.idx"
SEC_SOUMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
_BOURSES_SEC = {"NYSE": "NYSE", "Nasdaq": "NASDAQ", "NYSE American": "AMEX",
                "NYSE Arca": "NYSEARCA", "Cboe": "CBOE", "BATS": "CBOE"}
_DATE_ISO = re.compile(r"\d{4}-\d{2}-\d{2}")


def _trimestres(debut, fin):
    """(annee, trimestre) couvrant l'intervalle [debut, fin], dates ISO."""
    a, t = int(debut[:4]), (int(debut[5:7]) - 1) // 3 + 1
    fin_a, fin_t = int(fin[:4]), (int(fin[5:7]) - 1) // 3 + 1
    out = []
    while (a, t) <= (fin_a, fin_t):
        out.append((a, t))
        a, t = (a + 1, 1) if t == 4 else (a, t + 1)
    return out


def lignes_form25(texte):
    """Avis de radiation (25-NSE) d'un fichier form.idx de la SEC.

    Chaque ligne porte : type, raison sociale (plusieurs mots), CIK, date de depot,
    nom de fichier. On repere la date, puis le CIK juste avant elle : cette lecture
    ne depend pas de la largeur des colonnes."""
    out = []
    for ligne in texte.splitlines():
        m = ligne.split()
        if len(m) < 5 or not m[0].startswith("25-NSE"):
            continue
        i = next((k for k, x in enumerate(m) if _DATE_ISO.fullmatch(x)), None)
        if i is None or i < 3 or not m[i - 1].isdigit():
            continue
        out.append({"cik": int(m[i - 1]), "nom": " ".join(m[1:i - 1]), "date": m[i]})
    return out


def _avis_form25(debut, fin):
    """Tous les avis 25-NSE deposes entre debut et fin, par trimestre d'index."""
    avis = []
    for a, t in _trimestres(debut, fin):
        r = requests.get(SEC_INDEX.format(annee=a, trimestre=t),
                         headers=_edgar._UA, timeout=600)
        if r.status_code == 404:              # trimestre pas encore publie
            continue
        r.raise_for_status()
        avis += [x for x in lignes_form25(r.text) if debut <= x["date"] <= fin]
    return avis


def _soumissions(cik):
    """Tickers et places d'une societe, d'apres son dossier SEC."""
    r = requests.get(SEC_SOUMISSIONS.format(cik=cik), headers=_edgar._UA, timeout=_TIMEOUT)
    r.raise_for_status()
    j = r.json()
    return list(zip(j.get("tickers") or [], j.get("exchanges") or []))


def _cle_ticker(symbole):
    """Cle de comparaison : sans tiret ni point, en majuscules (BRK-B == BRK.B)."""
    return re.sub(r"[.\-]", "", symbole).upper()


def societes_radiees(debut=None, fin=None):
    """Societes radiees, par ticker Yahoo : {symbole: {date, exchange, name}}.

    Source : les avis de radiation 25-NSE de la SEC (publics, gratuits), date de depot.
    Une SOCIETE est radiee quand AUCUN de ses titres n'est encore cote : un avis qui
    ne vise qu'une action privilegiee ou un billet laisse la societe vivante. Les
    lignes privilegiees (-P..) d'une societe radiee ne sont pas retenues. Les avis de
    moins de trois mois sont ecartes : un depot recent peut etre annule."""
    import time
    from datetime import date as _date, timedelta
    if fin is None:
        fin = (_date.today() - timedelta(days=90)).isoformat()
    if debut is None:
        debut = (_date.today() - timedelta(days=760)).isoformat()   # ~24 mois + marge
    vivants = {_cle_ticker(s) for s in univers(("NASDAQ", "NYSE", "AMEX", "CBOE"))}
    out, vus = {}, set()
    for avis in _avis_form25(debut, fin):
        cik = avis["cik"]
        if cik in vus:
            continue
        vus.add(cik)
        dossier = _soumissions(cik)
        time.sleep(0.12)                                       # sous 10 requetes/s
        if any(_cle_ticker(t) in vivants for t, _ in dossier if t):
            continue                                           # societe encore cotee
        for ticker, place in dossier:
            bourse = _BOURSES_SEC.get(place)
            sym = symbole_yahoo(ticker, bourse) if (bourse and ticker) else None
            if sym and not _fmp._PREF_TICKER.search(sym):
                out.setdefault(sym, {"date": avis["date"], "exchange": bourse,
                                     "name": avis["nom"]})
    return out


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
        devise = (_avec_relance(lambda: t.info or {})).get("financialCurrency")
    except Exception as exc:                                  # noqa: BLE001
        raise FournisseurInjoignable(f"{symbole} : devise indisponible ({exc})") from exc
    return devise or _devise_par_suffixe(symbole)


def statements(symbol, limit=6):
    """Meme contrat que fmp.statements : {income, balance, cashflow} indexes par annee.

    Leve FournisseurInjoignable quand le TRANSPORT echoue ; un vide constate reste un
    vide, et la chaine aval le traite comme une absence de comptes."""
    try:
        t = _yf(symbol)
        inc, bal, cf = _avec_relance(lambda: (t.income_stmt, t.balance_sheet, t.cashflow))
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
        return _avec_relance(lambda: _yf(symbole).info or {})
    except Exception:                                         # noqa: BLE001
        return {}


# Libelles d'industrie Yahoo qui ne portent pas le nom du fournisseur precedent. Les
# reperes sectoriels (valuation/industry_stats.json) sont indexes par ces noms : sans
# cette table, une societe changerait de repere du seul fait de son fournisseur.
# MESUREE : libelle majoritaire observe sur les titres communs aux deux fournisseurs
# (build du 2026-12-03). Le tiret cadratin de Yahoo est normalise avant la lecture.
_INDUSTRIE_YAHOO_VERS_FMP = {
    "Airlines": "Airlines, Airports & Air Services",
    "Airports & Air Services": "Airlines, Airports & Air Services",
    "Apparel Manufacturing": "Apparel - Manufacturers",
    "Apparel Retail": "Apparel - Retail",
    "Auto & Truck Dealerships": "Auto - Dealerships",
    "Auto Manufacturers": "Auto - Manufacturers",
    "Auto Parts": "Auto - Parts",
    "Beverages - Brewers": "Beverages - Alcoholic",
    "Building Materials": "Construction Materials",
    "Building Products & Equipment": "Construction Materials",
    "Capital Markets": "Financial - Capital Markets",
    "Coking Coal": "Coal",
    "Confectioners": "Food Confectioners",
    "Credit Services": "Financial - Credit Services",
    "Diagnostics & Research": "Medical - Diagnostics & Research",
    "Electronic Components": "Hardware, Equipment & Parts",
    "Electronics & Computer Distribution": "Technology Distributors",
    "Farm & Heavy Construction Machinery": "Agricultural - Machinery",
    "Farm Products": "Agricultural Farm Products",
    "Financial Conglomerates": "Financial - Conglomerates",
    "Financial Data & Stock Exchanges": "Financial - Data & Stock Exchanges",
    "Footwear & Accessories": "Apparel - Footwear & Accessories",
    "Gambling": "Gambling, Resorts & Casinos",
    "Health Information Services": "Medical - Healthcare Information Services",
    "Healthcare Plans": "Medical - Healthcare Plans",
    "Home Improvement Retail": "Home Improvement",
    "Industrial Distribution": "Industrial - Distribution",
    "Infrastructure Operations": "Industrial - Infrastructure Operations",
    "Insurance Brokers": "Insurance - Brokers",
    "Internet Retail": "Specialty Retail",
    "Lodging": "Travel Lodging",
    "Lumber & Wood Production": "Paper, Lumber & Forest Products",
    "Medical Care Facilities": "Medical - Care Facilities",
    "Medical Devices": "Medical - Devices",
    "Medical Distribution": "Medical - Distribution",
    "Medical Instruments & Supplies": "Medical - Instruments & Supplies",
    "Metal Fabrication": "Manufacturing - Metal Fabrication",
    "Mortgage Finance": "Financial - Mortgages",
    "Oil & Gas E&P": "Oil & Gas Exploration & Production",
    "Other Industrial Metals & Mining": "Industrial Materials",
    "Other Precious Metals & Mining": "Other Precious Metals",
    "Paper & Paper Products": "Paper, Lumber & Forest Products",
    "Personal Services": "Personal Products & Services",
    "Pharmaceutical Retailers": "Medical - Pharmaceuticals",
    "Pollution & Treatment Controls": "Industrial - Pollution & Treatment Controls",
    "Real Estate Services": "Real Estate - Services",
    "Recreational Vehicles": "Auto - Recreational Vehicles",
    "Resorts & Casinos": "Gambling, Resorts & Casinos",
    "Scientific & Technical Instruments": "Hardware, Equipment & Parts",
    "Semiconductor Equipment & Materials": "Semiconductors",
    "Specialty Chemicals": "Chemicals - Specialty",
    "Specialty Industrial Machinery": "Industrial - Machinery",
    "Telecom Services": "Telecommunications Services",
    "Textile Manufacturing": "Manufacturing - Textiles",
    "Thermal Coal": "Coal",
    "Tools & Accessories": "Manufacturing - Tools & Accessories",
    "Utilities - Diversified": "Diversified Utilities",
    "Utilities - Independent Power Producers": "Independent Power Producers",
    "Utilities - Regulated Electric": "Regulated Electric",
    "Utilities - Regulated Gas": "Regulated Gas",
    "Utilities - Regulated Water": "Regulated Water",
    "Utilities - Renewable": "Renewable Utilities",
}


def industrie_fmp(libelle):
    """Libelle d'industrie dans le vocabulaire des reperes."""
    if not libelle:
        return libelle
    net = re.sub(r"\s*[\u2013\u2014]\s*", " - ", libelle)
    return _INDUSTRIE_YAHOO_VERS_FMP.get(net, net)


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
        items = _avec_relance(lambda: _yf(symbol).news or [])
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


def fundamentals_from_fmp(symbol, sr, entry, desc, reference=None):
    """Normalisation commune, avec le change libre (Yahoo) et sans recherche FMP."""
    return _fmp.fundamentals_from_fmp(symbol, sr, entry, desc, reference,
                                      fx=fx_to_usd, origine=lambda s, n: None)
_num = _fmp._num
_is_preferred = _fmp._is_preferred
_est_un_derive = _fmp._est_un_derive
_PREF_TICKER = _fmp._PREF_TICKER


def octets_consommes():
    return 0


def reinitialiser_les_octets():
    return None
