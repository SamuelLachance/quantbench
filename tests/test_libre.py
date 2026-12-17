"""Fournisseur gratuit (quantbench.data.libre) : tests hors ligne.

Aucun appel reseau : les telechargements sont remplaces par des textes fixes, et
les etats financiers par des DataFrame qui reproduisent la forme de yfinance.
"""

import datetime as dt

import pandas as pd
import pytest

from quantbench.data import libre


NASDAQ_TXT = """Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares
AAPL|Apple Inc. - Common Stock|Q|N|N|100|N|N
SPY|SPDR S&P 500 ETF Trust|Q|N|N|100|Y|N
ZTST|Test Corp - Common Stock|Q|Y|N|100|N|N
BACPR|Bank Example - Preferred Stock Series B|Q|N|N|100|N|N
File Creation Time: 1203202609:00
"""

OTHER_TXT = """ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol
BRK.B|Berkshire Hathaway Inc. Class B|N|BRK.B|N|100|N|BRK.B
JPM|JPMorgan Chase & Co. Common Stock|N|JPM|N|100|N|N|JPM
GLD|SPDR Gold Trust|P|GLD|Y|100|N|GLD
AMC|AMC Example Corp.|A|AMC|N|100|N|AMC
File Creation Time: 1203202609:00
"""


def test_nasdaq_exclut_etf_et_lignes_de_test():
    tickers = [r["symbol"] for r in libre.lignes_nasdaq(NASDAQ_TXT)]
    assert tickers == ["AAPL", "BACPR"], tickers
    assert all(r["exchange"] == "NASDAQ" for r in libre.lignes_nasdaq(NASDAQ_TXT))


def test_autres_bourses_codes_et_exclusions():
    lignes = libre.lignes_autres(OTHER_TXT)
    par_sym = {r["symbol"]: r["exchange"] for r in lignes}
    assert par_sym == {"BRK.B": "NYSE", "JPM": "NYSE", "AMC": "AMEX"}, par_sym


def test_symbole_yahoo_classes_et_suffixes():
    assert libre.symbole_yahoo("BRK.B", "NYSE") == "BRK-B"
    assert libre.symbole_yahoo("BBD.B", "TSX") == "BBD-B.TO"
    assert libre.symbole_yahoo("AW", "TSXV") == "AW.V"
    assert libre.symbole_yahoo("AAPL", "NASDAQ") == "AAPL"


def test_annuaire_tmx_donne_les_lignes_de_la_bourse_demandee():
    charge = {"results": [{"symbol": "AW", "name": "A&W"}, {"symbol": "", "name": "x"}]}
    assert libre.lignes_tmx(charge, "TSX") == [
        {"symbol": "AW", "name": "A&W", "exchange": "TSX"}]
    assert libre.lignes_tmx(None, "TSX") == []


def test_univers_applique_les_exclusions_et_les_devises(monkeypatch):
    fichiers = {"nasdaqlisted.txt": NASDAQ_TXT, "otherlisted.txt": OTHER_TXT}
    monkeypatch.setattr(libre, "_telecharger_texte",
                        lambda url: fichiers[url.rsplit("/", 1)[-1]])
    monkeypatch.setattr(libre, "_telecharger_json", lambda url: {"results": [
        {"symbol": "AW", "name": "A&W Food Services"}]} if "/tsx/a" in url else {})
    u = libre.univers(("NASDAQ", "NYSE", "AMEX", "TSX"))
    assert set(u) == {"AAPL", "BRK-B", "JPM", "AMC", "AW.TO"}, sorted(u)
    assert u["AW.TO"]["currency"] == "CAD" and u["AAPL"]["currency"] == "USD"
    assert "BACPR" not in u          # preferentielle exclue par le nom


def test_completer_ne_remplace_jamais_une_valeur_presente():
    sr = {"name": "X", "sector": None, "industry": "Banks", "price": None,
          "market_cap": 5.0, "beta": None, "exchange": "NASDAQ"}
    prof = {"sector": "Financial Services", "industry": "Autre", "price": 12.5,
            "marketCap": 99.0, "beta": 1.2}
    c = libre.completer_screener(sr, prof)
    assert c["sector"] == "Financial Services"
    assert c["industry"] == "Banks"          # deja present : conserve
    assert c["price"] == 12.5 and c["market_cap"] == 5.0 and c["beta"] == 1.2


def test_etats_renommes_aux_champs_fmp_et_annees_bornees():
    cols = [pd.Timestamp("2026-09-30"), pd.Timestamp("2025-09-30"), pd.Timestamp("2024-09-30")]
    inc = pd.DataFrame({cols[0]: [478.8e9, 158.0e9], cols[1]: [416.2e9, float("nan")],
                        cols[2]: [391.0e9, 123.2e9]},
                       index=["Total Revenue", "Operating Income"])
    bal = pd.DataFrame({cols[0]: [404.5e9], cols[1]: [359.2e9], cols[2]: [365.0e9]},
                       index=["Total Assets"])
    cf = pd.DataFrame({cols[0]: [145.1e9]}, index=["Operating Cash Flow"])
    lignes = libre._lignes_annuelles(inc, libre._MAP_INC, 2)
    assert set(lignes) == {2026, 2025}, lignes.keys()          # limite a deux exercices
    assert lignes[2026]["revenue"] == 478.8e9
    assert lignes[2026]["fiscalYear"] == "2026" and lignes[2026]["date"] == "2026-09-30"
    assert lignes[2025]["operatingIncome"] is None              # NaN -> absent, pas 0
    assert lignes[2026]["netIncome"] is None                    # libelle absent
    b = libre._lignes_annuelles(bal, libre._MAP_BAL, 6)
    assert b[2026]["totalAssets"] == 404.5e9
    c = libre._lignes_annuelles(cf, libre._MAP_CF, 6)
    assert c[2026]["operatingCashFlow"] == 145.1e9
    assert libre._lignes_annuelles(None, libre._MAP_BAL, 6) == {}


def test_devise_des_etats_par_suffixe_quand_yahoo_ne_la_donne_pas():
    class T:
        info = {}
    assert libre._devise_des_etats("AW.TO", T()) == "CAD"
    assert libre._devise_des_etats("AAPL", T()) == "USD"
    T.info = {"financialCurrency": "EUR"}
    assert libre._devise_des_etats("SAP", T()) == "EUR"


def test_statements_transport_en_echec_leve_fournisseur_injoignable(monkeypatch):
    class Casse:
        @property
        def income_stmt(self):
            raise RuntimeError("429 Too Many Requests")
    monkeypatch.setattr(libre, "_yf", lambda s: Casse())
    with pytest.raises(libre.FournisseurInjoignable):
        libre.statements("AAPL")


def test_une_serie_vide_reste_un_vide_et_non_une_erreur(monkeypatch):
    class Vide:
        income_stmt = pd.DataFrame()
        balance_sheet = pd.DataFrame()
        cashflow = pd.DataFrame()
        info = {"financialCurrency": "USD"}
    monkeypatch.setattr(libre, "_yf", lambda s: Vide())
    out = libre.statements("ZZZZ")
    assert out == {"income": {}, "balance": {}, "cashflow": {}}


def test_historique_garde_les_dernieres_seances_et_ignore_les_trous(monkeypatch):
    serie = [{"date": (dt.date(2026, 11, 2) + dt.timedelta(days=i)).isoformat(),
              "close": 10.0 + i if i != 2 else None, "volume": 100 + i, "close_brut": 0}
             for i in range(6)]
    monkeypatch.setattr(libre, "_chart_ohlcv", lambda s, r="2y", i="1d": serie)
    h = libre.history_ohlcv("X", days=3)
    assert [x["close"] for x in h] == [13.0, 14.0, 15.0]
    assert libre.history_closes("X", days=2) == [14.0, 15.0]


def test_nouvelles_normalisees_format_fmp(monkeypatch):
    class T:
        news = [{"content": {"title": "Titre", "provider": {"displayName": "Reuters"},
                             "canonicalUrl": {"url": "https://ex.test/a"},
                             "pubDate": "2026-12-03T09:22:44Z"}},
                {"title": "Brut", "publisher": "Y", "link": "https://ex.test/b",
                 "providerPublishTime": 1796300000}]
    monkeypatch.setattr(libre, "_yf", lambda s: T())
    n = libre.news("X", limit=8)
    assert n[0] == {"title": "Titre", "publisher": "Reuters", "url": "https://ex.test/a",
                    "pubDate": "2026-12-03 09:22:44"}
    assert n[1]["url"] == "https://ex.test/b" and n[1]["publisher"] == "Y"
    assert n[1]["pubDate"] and len(n[1]["pubDate"]) == 19


FORM_IDX = """Form Type   Company Name                                  CIK        Date Filed  File Name
---------------------------------------------------------------------------------------------
25-NSE     Example Holdings Corp                          1234567    2025-03-14  edgar/data/1234567/0001.txt
25-NSE/A   Shell Mining Inc.                              7654321    2025-04-02  edgar/data/7654321/0002.txt
10-K       Example Holdings Corp                          1234567    2025-03-01  edgar/data/1234567/0003.txt
25-NSE     Vieille Societe Ltd                            1111111    2023-01-05  edgar/data/1111111/0004.txt
"""


def test_avis_de_radiation_lus_par_date_et_cik():
    avis = libre.lignes_form25(FORM_IDX)
    assert [(a["cik"], a["nom"], a["date"]) for a in avis] == [
        (1234567, "Example Holdings Corp", "2025-03-14"),
        (7654321, "Shell Mining Inc.", "2025-04-02"),
        (1111111, "Vieille Societe Ltd", "2023-01-05")]


def test_trimestres_couvrent_l_intervalle():
    assert libre._trimestres("2024-11-20", "2025-02-03") == [(2024, 4), (2025, 1)]
    assert libre._trimestres("2025-01-01", "2025-01-01") == [(2025, 1)]


def test_radiees_societe_vraiment_disparue_seulement(monkeypatch):
    monkeypatch.setattr(libre, "_avis_form25", lambda d, f: [
        {"cik": 1234567, "nom": "Example Holdings Corp", "date": "2025-03-14"},   # disparue
        {"cik": 7654321, "nom": "Vivante Corp", "date": "2025-04-02"},            # encore cotee
        {"cik": 9999999, "nom": "Shell Mining Inc.", "date": "2025-05-02"}])      # disparue
    dossiers = {1234567: [("EXH", "Nasdaq"), ("EXH-PA", "Nasdaq")],
                7654321: [("VIV", "NYSE"), ("VIV-PA", "NYSE"), ("VBILL", "NYSE")],
                9999999: [("BRK.B", "NYSE")]}
    monkeypatch.setattr(libre, "_soumissions", lambda cik: dossiers[cik])
    monkeypatch.setattr(libre, "univers", lambda ex: {"VIV": {}, "AAPL": {}})
    monkeypatch.setattr("time.sleep", lambda s: None)
    r = libre.societes_radiees("2024-12-01", "2026-01-01")
    # Vivante reste cotee (VIV) : ni elle ni ses lignes ne sont radiees.
    assert set(r) == {"EXH", "BRK-B"}, r
    assert r["EXH"] == {"date": "2025-03-14", "exchange": "NASDAQ", "name": "Example Holdings Corp"}
    assert r["BRK-B"]["exchange"] == "NYSE"


def test_interface_identique_au_fournisseur_precedent():
    from quantbench.data import fmp
    for nom in ("statements", "profile", "screener", "history_ohlcv", "history_closes",
                "volume_dollars_median", "news", "fx_to_usd", "financials_from_fmp",
                "fundamentals_from_fmp", "societes_radiees", "octets_consommes",
                "reinitialiser_les_octets"):
        assert hasattr(libre, nom), nom
        assert hasattr(fmp, nom), nom
    assert issubclass(libre.FournisseurInjoignable, fmp.FournisseurInjoignable)


def test_annuaire_canadien_ecarte_etf_cdr_et_lignes_couvertes(monkeypatch):
    fichiers = {"nasdaqlisted.txt": NASDAQ_TXT, "otherlisted.txt": OTHER_TXT}
    monkeypatch.setattr(libre, "_telecharger_texte",
                        lambda url: fichiers[url.rsplit("/", 1)[-1]])
    tmx = {"results": [
        {"symbol": "AW", "name": "A&W Food Services of Canada Inc."},
        {"symbol": "XGD", "name": "iShares S&P/TSX Global Gold Index ETF"},
        {"symbol": "ABT", "name": "Abbott Labs CDR (CAD Hedged)"},
        {"symbol": "RIC", "name": "RioCan Real Estate Investment Trust"},
    ]}
    monkeypatch.setattr(libre, "_telecharger_json", lambda url: tmx if "/tsx/a" in url else {})
    u = libre.univers(("TSX",))
    assert set(u) == {"AW.TO", "RIC.TO"}, sorted(u)   # la fiducie immobiliere reste


def test_industries_yahoo_renommees_au_vocabulaire_des_reperes():
    assert libre.industrie_fmp("Capital Markets") == "Financial - Capital Markets"
    assert libre.industrie_fmp("Banks - Regional") == "Banks - Regional"   # deja commun
    # Chaque libelle Yahoo de la table est bien remplace, et sa cible n'est pas elle-meme
    # une cle Yahoo : la table ne peut pas chainer.
    for yahoo, fmp_ in libre._INDUSTRIE_YAHOO_VERS_FMP.items():
        assert fmp_ != yahoo and fmp_ not in libre._INDUSTRIE_YAHOO_VERS_FMP


def test_dette_totale_reconstituee_et_ebit_economique_sans_publication():
    bal = {2025: {"totalDebt": None, "shortTermDebt": 2.0, "longTermDebt": 5.0}}
    inc = {2025: {"operatingIncome": None, "incomeBeforeTax": 10.0, "interestExpense": -3.0}}
    libre._completer_lignes(inc, bal)
    assert bal[2025]["totalDebt"] == 7.0
    assert inc[2025]["operatingIncome"] == 13.0
    # Quand la source publie la donnee, elle n'est jamais remplacee.
    bal2 = {2025: {"totalDebt": 9.0, "shortTermDebt": 2.0, "longTermDebt": 5.0}}
    libre._completer_lignes({}, bal2)
    assert bal2[2025]["totalDebt"] == 9.0
