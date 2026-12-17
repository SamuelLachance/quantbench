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
import json
import os
import re
import threading
import time

import requests

from . import edgar as _edgar
from . import fmp as _fmp
from . import market as _market
from . import sec_bloc

_TIMEOUT = 30
_UA = {"User-Agent": "QuantBench/1.0 (+https://github.com/SamuelLachance/quantbench)"}


_BOURSES_CANADA = ("TSX", "TSXV")
_SUFFIXE = {"TSX": ".TO", "TSXV": ".V"}

# Champs FMP -> libelles Yahoo possibles, par ordre de preference.
_MAP_INC = {
    "revenue": ("Total Revenue",),
    "_revenu_exploitation": ("Operating Revenue",),
    "incomeTaxExpense": ("Tax Provision",),
    "costOfRevenue": ("Cost Of Revenue",),
    "grossProfit": ("Gross Profit",),
    "operatingIncome": ("Operating Income", "EBIT"),
    "sellingGeneralAndAdministrativeExpenses": (
        "Selling General And Administration",),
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
    "totalLiabilities": ("Total Liabilities Net Minority Interest",),
    "preferredStock": ("Preferred Stock",),
    "minorityInterest": ("Minority Interest",),
    "cashAndShortTermInvestments": ("Cash Cash Equivalents And Short Term Investments",),
    "cashAndCashEquivalents": ("Cash And Cash Equivalents", "Cash Financial"),
    "goodwill": ("Goodwill",),
    "intangibleAssets": ("Other Intangible Assets",),
    "goodwillAndIntangibleAssets": ("Goodwill And Other Intangible Assets",),
    "ordinarySharesOutstanding": ("Ordinary Shares Number", "Share Issued"),
    # Dette exigible a douze mois (mur de refinancement, d8). La part de location
    # financiere courante est lue separement, comme dans le format d'origine.
    "shortTermDebt": ("Current Debt",),
    "_dette_longue_et_location": ("Long Term Debt And Capital Lease Obligation",),
    "_dette_et_location_courantes": ("Current Debt And Capital Lease Obligation",),
    "capitalLeaseObligationsCurrent": ("Current Capital Lease Obligation",),
}
_MAP_CF = {
    "operatingCashFlow": ("Operating Cash Flow",
                          "Cash Flow From Continuing Operating Activities",
                          "Cash Flowsfromusedin Operating Activities Direct"),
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


_REFUS = {}                  # point d'acces -> refus de transport consecutifs
_SEUIL_DISJONCTEUR = 20


def disjoncteur_ouvert(acces="comptes"):
    """Vrai quand Yahoo refuse tout : insister ne ferait que prolonger la coupure."""
    return _REFUS.get(acces, 0) >= _SEUIL_DISJONCTEUR


def _lire(acces, url, params, essais=3):
    """GET JSON. Seule une reponse 200 ou 404 LISIBLE dit quelque chose du titre ; tout
    le reste est un echec de transport, et leve FournisseurInjoignable."""
    if disjoncteur_ouvert(acces):
        raise FournisseurInjoignable(f"{acces} : coupure Yahoo, appels suspendus")
    for essai in range(essais):
        _attendre_son_tour_yahoo()
        try:
            r = requests.get(url, params=params, headers=_market._YUA, timeout=_TIMEOUT)
            if r.status_code in (200, 404):
                j = r.json()
                _REFUS[acces] = 0
                return j
            motif = f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError) as exc:
            motif = type(exc).__name__
        if essai < essais - 1:
            time.sleep(2.0 * 2 ** essai)
    _REFUS[acces] = _REFUS.get(acces, 0) + 1
    if _REFUS[acces] in (1, _SEUIL_DISJONCTEUR):
        print(f"  [transport] {acces} : {motif} ({_REFUS[acces]} refus de suite)", flush=True)
    raise FournisseurInjoignable(f"{acces} : {motif}")


def _avec_relance(appel, essais=4):
    """Relance un appel yfinance (screener, profil, nouvelles) refuse de facon transitoire."""
    for essai in range(essais):
        try:
            _attendre_son_tour_yahoo()
            return appel()
        except Exception as exc:                              # noqa: BLE001
            transitoire = any(m in str(exc) for m in _MOTIFS_TRANSITOIRES)
            if essai == essais - 1 or not transitoire:
                raise
            time.sleep(1.5 * (2 ** essai))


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
                                     "market_cap": _fmp._num(x.get("marketCap")),
                                     "volume_moyen": _fmp._num(
                                         x.get("averageDailyVolume3Month"))})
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

    Le beta n'y figure pas : `completer_screener` le lit sur le profil du titre.

    L'univers se lit UNE fois par build : `QUANTBENCH_UNIVERS` designe le fichier prepare
    en amont. Relu par chaque etape, il epuisait a lui seul le debit tolere par Yahoo."""
    chemin = os.environ.get("QUANTBENCH_UNIVERS")
    if chemin:
        with open(chemin, encoding="utf-8") as f:
            return {s: r for s, r in json.load(f).items() if r["exchange"] in exchanges}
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
                out.setdefault(sym, {"date": avis["date"], "exchange": bourse, "cik": cik,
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
    if not out.get("country"):
        out["country"] = _PAYS.get(prof.get("country") or "")
    return out


# Le moteur attend un code ISO a deux lettres (taux d'impot, prime de risque pays).
_PAYS = {
    "United States": "US", "Canada": "CA", "United Kingdom": "GB", "China": "CN",
    "Hong Kong": "HK", "Macau": "MO", "Taiwan": "TW", "Japan": "JP", "South Korea": "KR",
    "Singapore": "SG", "Malaysia": "MY", "Thailand": "TH", "Indonesia": "ID",
    "Philippines": "PH", "Vietnam": "VN", "India": "IN", "Australia": "AU",
    "New Zealand": "NZ", "Switzerland": "CH", "Germany": "DE", "France": "FR",
    "Italy": "IT", "Spain": "ES", "Portugal": "PT", "Netherlands": "NL", "Belgium": "BE",
    "Luxembourg": "LU", "Austria": "AT", "Ireland": "IE", "Denmark": "DK", "Sweden": "SE",
    "Norway": "NO", "Finland": "FI", "Iceland": "IS", "Poland": "PL", "Greece": "GR",
    "Cyprus": "CY", "Malta": "MT", "Czech Republic": "CZ", "Hungary": "HU",
    "Turkey": "TR", "Russia": "RU", "Ukraine": "UA", "Kazakhstan": "KZ", "Israel": "IL",
    "United Arab Emirates": "AE", "Saudi Arabia": "SA", "Qatar": "QA", "Jordan": "JO",
    "Egypt": "EG", "South Africa": "ZA", "Nigeria": "NG", "Kenya": "KE", "Ghana": "GH",
    "Brazil": "BR", "Mexico": "MX", "Argentina": "AR", "Chile": "CL", "Colombia": "CO",
    "Peru": "PE", "Uruguay": "UY", "Panama": "PA", "Costa Rica": "CR", "Bermuda": "BM",
    "Cayman Islands": "KY", "Bahamas": "BS", "British Virgin Islands": "VG",
    "Puerto Rico": "PR", "Guernsey": "GG", "Jersey": "JE", "Isle of Man": "IM",
    "Monaco": "MC", "Gibraltar": "GI", "Mauritius": "MU",
}


# --------------------------------------------------------------------------- #
# Etats financiers, profil
# --------------------------------------------------------------------------- #
_COMPTES = "https://query2.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/"
DEVISE_INCONNUE = "XXX"      # code ISO 4217 : aucun taux n'existe, le titre est ecarte


def _type(libelle):
    return libelle.replace(" ", "")


def _etats_bruts(symbole, periode="annual"):
    """{date: {poste: (valeur, devise)}}, en UNE requete pour les trois etats.

    yfinance en fait plusieurs et rend un tableau vide quand Yahoo refuse : 7 020 titres
    ont ainsi ete declares sans comptes alors que Yahoo avait coupe l'acces."""
    postes = sorted({_type(x) for m in (_MAP_INC, _MAP_BAL, _MAP_CF)
                     for libs in m.values() for x in libs})
    j = _lire("comptes", _COMPTES + symbole, {
        "symbol": symbole, "type": ",".join(periode + p for p in postes),
        "period1": 493590046, "period2": int(time.time()), "merge": "false"})
    out = {}
    for bloc in (j.get("timeseries") or {}).get("result") or []:
        for cle, points in bloc.items():
            if not cle.startswith(periode) or not isinstance(points, list):
                continue
            for x in points:
                v = _fmp._num(((x or {}).get("reportedValue") or {}).get("raw"))
                if v is not None and x.get("asOfDate"):
                    out.setdefault(x["asOfDate"], {})[cle[len(periode):]] = (
                        v, x.get("currencyCode"))
    return out


def _en_une_devise(bruts):
    """Toutes les valeurs dans la devise dominante du dernier exercice.

    La devise se lit sur CHAQUE valeur : le profil peut etre muet (NPRRF, en yens, lue
    en dollars, ressortait a +11 292 %) et une societe change parfois de devise."""
    if not bruts:
        return DEVISE_INCONNUE, {}
    compte = {}
    for v, d in bruts[max(bruts)].values():
        if d:
            compte[d] = compte.get(d, 0) + 1
    # Aucune devise publiee : les valeurs sont gardees, marquees indechiffrables. La
    # validation ecarte alors le titre pour ce motif, au lieu de supposer des dollars.
    cible = max(compte, key=compte.get) if compte else DEVISE_INCONNUE
    out = {}
    for date, postes in bruts.items():
        for poste, (v, d) in postes.items():
            if d and d != cible and "Shares" not in poste:
                a, b = fx_to_usd(d), fx_to_usd(cible)
                if not a or not b:
                    continue
                v = v * a / b
            out.setdefault(date, {})[poste] = v
    return cible, out


def _lignes(valeurs, correspondance, limite):
    """Une ligne par exercice, aux noms de champs FMP. Un exercice presque vide (la
    cinquieme colonne de Yahoo) n'est pas un exercice : il est ecarte."""
    plein = max((len(p) for p in valeurs.values()), default=0)
    out = {}
    for date in sorted((d for d, p in valeurs.items() if len(p) >= 0.4 * plein),
                       reverse=True)[:limite]:
        p = valeurs[date]
        ligne = {champ: next((p[_type(x)] for x in libs if _type(x) in p), None)
                 for champ, libs in correspondance.items()}
        ligne["fiscalYear"], ligne["date"] = date[:4], date
        out.setdefault(int(date[:4]), ligne)
    return out


def _completer_lignes(inc, bal):
    """Champs que Yahoo ne publie pas toujours, reconstitues par identite comptable."""
    for annee, ligne in bal.items():
        ensemble = ligne.pop("_dette_et_location_courantes", None)
        if ligne.get("shortTermDebt") is None and ensemble is not None:
            # La location y est deja comprise : la compter a part la doublerait.
            ligne["shortTermDebt"], ligne["capitalLeaseObligationsCurrent"] = ensemble, 0.0
        longue = ligne.pop("_dette_longue_et_location", None)
        if ligne.get("shortTermDebt") is None:
            # Yahoo omet une ligne nulle. La part a douze mois est ce qui reste de la dette
            # totale une fois la part longue retiree ; sans aucune dette, elle est nulle.
            longue = longue if longue is not None else ligne.get("longTermDebt")
            if ligne.get("totalDebt") is not None:
                ligne["shortTermDebt"] = max(0.0, ligne["totalDebt"] - (longue or 0.0))
                ligne["capitalLeaseObligationsCurrent"] = 0.0
            elif (longue is None and ligne.get("totalAssets") is not None
                  and annee in inc and not inc[annee].get("interestExpense")):
                # Des interets payes prouvent une dette : E.ON, 44 Md$ d'emprunts non
                # publies par Yahoo, passait sinon pour une societe sans dette.
                ligne["shortTermDebt"] = ligne["totalDebt"] = 0.0
        if ligne.get("totalDebt") is None:
            morceaux = [ligne.get("shortTermDebt"), ligne.get("longTermDebt")]
            if any(m is not None for m in morceaux):
                ligne["totalDebt"] = sum(abs(m) for m in morceaux if m is not None)
    for annee, ligne in inc.items():
        exploitation = ligne.pop("_revenu_exploitation", None)
        brut, cout = ligne.get("grossProfit"), ligne.get("costOfRevenue")
        interets = abs(ligne.get("interestExpense") or 0.0)
        if ligne.get("revenue") is None:
            if brut is not None and cout is not None:
                ligne["revenue"] = brut + cout
            elif exploitation is not None and brut is None and cout is None:
                # Ni marge brute ni cout des ventes : compte de resultat de preteur, dont
                # Yahoo publie le revenu NET d'interets. Le format d'origine est brut.
                ligne["revenue"] = exploitation + interets
            else:
                ligne["revenue"] = exploitation
        if ligne.get("operatingIncome") is None and ligne.get("incomeBeforeTax") is not None:
            ligne["operatingIncome"] = ligne["incomeBeforeTax"] + interets
        if ligne.get("weightedAverageShsOutDil") is None:
            # Yahoo ne publie plus la moyenne ponderee : nombre d'actions a la cloture.
            ligne["weightedAverageShsOutDil"] = (bal.get(annee) or {}).get(
                "ordinarySharesOutstanding")
            ligne["actions_de_cloture"] = True


def _etats(symbole, limite, periode="annual"):
    devise, valeurs = _en_une_devise(_etats_bruts(symbole, periode))
    if periode == "annual":
        out = {"income": _lignes(valeurs, _MAP_INC, limite),
               "balance": _lignes(valeurs, _MAP_BAL, limite),
               "cashflow": _lignes(valeurs, _MAP_CF, limite)}
        _completer_lignes(out["income"], out["balance"])
        for kind in ("income", "balance"):
            for row in out[kind].values():
                row["reportedCurrency"] = devise
        return out
    trimestres = []
    for date in sorted(valeurs, reverse=True)[:limite]:
        un = {date: valeurs[date]}
        inc, bal = _lignes(un, _MAP_INC, 1), _lignes(un, _MAP_BAL, 1)
        _completer_lignes(inc, bal)
        for row in (*inc.values(), *bal.values()):
            row["reportedCurrency"] = devise
        trimestres.append((next(iter(inc.values())), next(iter(bal.values()))))
    return trimestres


def statements(symbol, limit=6):
    """Meme contrat que fmp.statements. Leve FournisseurInjoignable si le TRANSPORT
    echoue ; un vide rendu ici est une absence constatee."""
    out = _etats(symbol, limit)
    sec = _etats_sec().get(symbol)
    if sec:
        sec_bloc.completer(out, sec, limit)
        for row in out["income"].values():
            row["cik"] = sec["cik"]                     # liens vers les rapports SEC
    return out


@functools.lru_cache(maxsize=1)
def _etats_sec():
    """Historique SEC prepare en amont du build (voir sec_bloc), ou rien."""
    chemin = os.environ.get("QUANTBENCH_ETATS_SEC")
    if not chemin:
        return {}
    with open(chemin, encoding="utf-8") as f:
        brut = json.load(f)
    return {t: {"cik": e["cik"], **{k: {int(a): l for a, l in e[k].items()}
                                    for k in ("income", "balance", "cashflow")}}
            for t, e in brut.items()}


def trimestres(symbol, limit=4):
    """[(compte de resultat, bilan)] des derniers trimestres, du plus recent au plus ancien."""
    return _etats(symbol, limit, "quarterly")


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
_SPARK = "https://query1.finance.yahoo.com/v8/finance/spark"
_LOT_SPARK = 20              # au-dela, Yahoo repond 400
_COURS = {}
_JOURS_DE_BOURSE = {}        # region -> seances, lues sur un titre echange chaque jour
_TEMOINS = {"us": "AAPL", "ca": "RY.TO"}


def _region(symbole):
    return "ca" if symbole.endswith((".TO", ".V")) else "us"


def _sans_trou(serie, jours):
    """Reporte le dernier cours sur les seances sans echange.

    Yahoo ne rend que les jours de transaction : un titre de gre a gre echange un jour
    sur quatre n'avait plus deux cents cours, et perdait son signal court terme."""
    if not serie or not jours:
        return serie
    par_jour, out, dernier = {x["date"]: x["close"] for x in serie}, [], None
    for j in sorted(set(jours) | set(par_jour)):
        dernier = par_jour.get(j, dernier)
        if dernier:
            out.append({"date": j, "close": dernier, "volume": None})
    return out


def _jour(horodatage):
    return _dt.datetime.fromtimestamp(horodatage, _dt.timezone.utc).date().isoformat()


def precharger_cours(symboles, rng="2y"):
    """Clotures quotidiennes par lots : mille appels pour l'univers au lieu de vingt mille."""
    reste = [s for s in symboles if s not in _COURS]
    for r in {_region(s) for s in reste} - set(_JOURS_DE_BOURSE):
        try:
            j = _lire("cours", _SPARK, {"symbols": _TEMOINS[r], "range": rng,
                                        "interval": "1d"})
            _JOURS_DE_BOURSE[r] = [_jour(t) for t in j[_TEMOINS[r]]["timestamp"]]
        except (FournisseurInjoignable, KeyError, TypeError):
            pass                           # sans calendrier, la serie reste telle quelle
    for i in range(0, len(reste), _LOT_SPARK):
        lot = reste[i:i + _LOT_SPARK]
        try:
            j = _lire("cours", _SPARK, {"symbols": ",".join(lot), "range": rng,
                                        "interval": "1d"})
        except FournisseurInjoignable:
            continue                       # absent de _COURS : « non recupere », jamais vide
        for s in lot:
            x = j.get(s) or {}
            _COURS[s] = _sans_trou(
                [{"date": _jour(t), "close": c, "volume": None}
                 for t, c in zip(x.get("timestamp") or [], x.get("close") or []) if c],
                _JOURS_DE_BOURSE.get(_region(s)))


def cours_non_recuperes(symbole):
    return symbole not in _COURS


def history_ohlcv(symbol, days=400):
    """Clotures quotidiennes, ancien -> recent. Ajustees des divisions, PAS des dividendes.

    Leve FournisseurInjoignable si Yahoo n'a pas repondu : une serie non recuperee n'est
    pas une serie vide."""
    if symbol not in _COURS:
        precharger_cours([symbol])
    if symbol not in _COURS:
        raise FournisseurInjoignable(f"{symbol} : cours non recuperes")
    return _COURS[symbol][-days:] if days else _COURS[symbol]


def history_closes(symbol, days=400):
    return [x["close"] for x in history_ohlcv(symbol, days)]


volume_dollars_median = _fmp.volume_dollars_median
_TAUX = {}


def fx_to_usd(devise):
    """Taux vers le dollar. Seul un SUCCES est memorise : `market.fx_to_usd` retient aussi
    ses echecs, et une coupure d'un instant ecartait la devise pour tout le build."""
    if devise == DEVISE_INCONNUE:
        return None
    if devise not in _TAUX:
        t = _market.fx_to_usd.__wrapped__(devise)
        if t is None:
            return None
        _TAUX[devise] = t
    return _TAUX[devise]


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
    f = _fmp.fundamentals_from_fmp(symbol, sr, entry, desc, reference,
                                   fx=fx_to_usd, origine=lambda s, n: None)
    inc = entry.get("income") or {}
    if f and inc and inc[max(inc)].get("actions_de_cloture"):
        # Un nombre de cloture n'est pas la moyenne diluee deposee : le confronter au
        # nombre implicite plafonnerait a tort la note (`base_actionnaire_incoherente`).
        f["actions_publiees"] = None
    return f
_num = _fmp._num
_is_preferred = _fmp._is_preferred
_est_un_derive = _fmp._est_un_derive
_PREF_TICKER = _fmp._PREF_TICKER


def octets_consommes():
    return 0


def reinitialiser_les_octets():
    return None


if __name__ == "__main__":                                # python -m quantbench.data.libre F
    import sys
    tout = screener(tuple(_PLACES))
    with open(sys.argv[1], "w", encoding="utf-8") as fichier:
        json.dump(tout, fichier)
    print(f"univers : {len(tout)} titres, "
          f"{sum(not r['industry'] for r in tout.values())} sans industrie")
