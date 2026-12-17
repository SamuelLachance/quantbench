"""Fournisseur gratuit (quantbench.data.libre) : tests hors ligne.

Aucun appel reseau : les telechargements sont remplaces par des textes fixes, et
les etats financiers par des DataFrame qui reproduisent la forme de yfinance.
"""

import pytest

from quantbench.data import libre


def test_symbole_yahoo_classes_et_suffixes():
    assert libre.symbole_yahoo("BRK.B", "NYSE") == "BRK-B"
    assert libre.symbole_yahoo("BBD.B", "TSX") == "BBD-B.TO"
    assert libre.symbole_yahoo("AW", "TSXV") == "AW.V"
    assert libre.symbole_yahoo("AAPL", "NASDAQ") == "AAPL"


def test_completer_ne_remplace_jamais_une_valeur_presente():
    sr = {"name": "X", "sector": None, "industry": "Banks", "price": None,
          "market_cap": 5.0, "beta": None, "exchange": "NASDAQ"}
    prof = {"sector": "Financial Services", "industry": "Autre", "price": 12.5,
            "marketCap": 99.0, "beta": 1.2}
    c = libre.completer_screener(sr, prof)
    assert c["sector"] == "Financial Services"
    assert c["industry"] == "Banks"          # deja present : conserve
    assert c["price"] == 12.5 and c["market_cap"] == 5.0 and c["beta"] == 1.2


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
    assert r["EXH"] == {"date": "2025-03-14", "exchange": "NASDAQ", "cik": 1234567,
                        "name": "Example Holdings Corp"}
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


def _faux_ecran(monkeypatch, lignes, total=None):
    import yfinance as yf
    def screen(q, size, offset, **_):
        return {"total": len(lignes) if total is None else total,
                "quotes": lignes[offset:offset + size]}
    monkeypatch.setattr(yf, "screen", screen)
    monkeypatch.setattr(libre, "_attendre_son_tour_yahoo", lambda: None)


def test_une_pagination_incomplete_est_refusee(monkeypatch):
    """Au-dela de 10 000 lignes, Yahoo ressert la premiere page : 23 % des titres de
    gre a gre disparaissaient de l'univers sans aucune erreur."""
    lignes = [{"symbol": f"T{i}"} for i in range(300)]
    _faux_ecran(monkeypatch, lignes)
    assert len(libre._ecran("us", ("eq", ("exchange", "NYQ")))) == 300
    _faux_ecran(monkeypatch, lignes, total=400)
    with pytest.raises(libre.FournisseurInjoignable):
        libre._ecran("us", ("eq", ("exchange", "NYQ")))
    _faux_ecran(monkeypatch, lignes, total=9765)
    with pytest.raises(libre.FournisseurInjoignable):
        libre._ecran("us", ("eq", ("exchange", "PNK")))


def test_les_cdr_ne_sont_pas_des_actions(monkeypatch):
    """HRMS.TO, certificat d'une fraction d'action Hermes, etait valorise comme une
    action entiere et faisait refuser le build du site."""
    e = lambda s, n: {"symbol": s, "longName": n, "quoteType": "EQUITY", "currency": "CAD",
                      "regularMarketPrice": 9.2, "marketCap": 1e9}
    monkeypatch.setattr(libre, "_ecran", lambda r, *f: {x["symbol"]: x for x in (
        e("HRMS.TO", "Hermes International S.C.A. CDR"),
        e("REI-UN.TO", "RioCan Real Estate Investment Trust"))})
    u = libre.univers(("TSX",))
    assert set(u) == {"REI-UN.TO"} and u["REI-UN.TO"]["market_cap"] == 1e9


def test_le_gre_a_gre_couvre_toutes_ses_places(monkeypatch):
    vus = []
    monkeypatch.setattr(libre, "_ecran", lambda r, *f: vus.append(f[0][1][1]) or {})
    libre.univers(("OTC",))
    assert set(vus) == {"PNK", "OQB", "OQX", "OID"}      # OID porte Nestle


def test_industries_dans_le_vocabulaire_des_reperes():
    assert libre.industrie_fmp("Banks\u2014Regional") == "Banks - Regional"
    assert libre.industrie_fmp("Oil & Gas E&P") == "Oil & Gas Exploration & Production"
    assert libre.industrie_fmp(None) is None


class _Rep:
    def __init__(self, code, corps=None):
        self.status_code, self._c = code, corps

    def json(self):
        if self._c is None:
            raise ValueError("illisible")
        return self._c


@pytest.fixture
def yahoo(monkeypatch):
    """Remplace le reseau par une file de reponses ; compte les appels."""
    file, vus = [], []
    def get(url, params=None, **_):
        vus.append(params)
        r = file.pop(0) if len(file) > 1 else file[0]
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(libre.requests, "get", get)
    monkeypatch.setattr(libre.time, "sleep", lambda s: None)
    monkeypatch.setattr(libre, "_REFUS", {})
    monkeypatch.setattr(libre, "_COURS", {})
    monkeypatch.setattr(libre, "_TAUX", {"USD": 1.0, "JPY": 0.0065, "CAD": 0.7})
    return file, vus


def _comptes(par_date, devise="USD"):
    blocs = {}
    for date, postes in par_date.items():
        for k, v in postes.items():
            v, d = v if isinstance(v, tuple) else (v, devise)
            blocs.setdefault(k, []).append(
                {"asOfDate": date, "currencyCode": d, "reportedValue": {"raw": v}})
    return _Rep(200, {"timeseries": {"result": [{"annual" + k: l} for k, l in blocs.items()]}})


@pytest.mark.parametrize("panne", [_Rep(401, {}), _Rep(403, {}), _Rep(429, {}), _Rep(500, {}),
                                   _Rep(200, None), libre.requests.Timeout()])
def test_une_panne_n_est_jamais_une_absence_de_comptes(yahoo, panne):
    """7 020 titres ont ete declares sans comptes alors que Yahoo refusait les appels."""
    yahoo[0].append(panne)
    with pytest.raises(libre.FournisseurInjoignable):
        libre.statements("AAPL")
    with pytest.raises(libre.FournisseurInjoignable):
        libre.history_ohlcv("AAPL")


def test_un_vide_constate_reste_un_vide(yahoo):
    yahoo[0].append(_Rep(200, {"timeseries": {"result": []}}))
    assert libre.statements("URBF") == {"income": {}, "balance": {}, "cashflow": {}}


def test_un_echec_passager_est_relu(yahoo):
    yahoo[0].extend([_Rep(429, {}), _comptes({"2025-12-31": {"OperatingRevenue": 5.0}})])
    assert libre.statements("X")["income"][2025]["revenue"] == 5.0 and len(yahoo[1]) == 2


def test_le_disjoncteur_cesse_d_appeler(yahoo):
    yahoo[0].append(_Rep(429, {}))
    for _ in range(60):
        with pytest.raises(libre.FournisseurInjoignable):
            libre.statements("X")
    assert libre.disjoncteur_ouvert() and len(yahoo[1]) == 3 * libre._SEUIL_DISJONCTEUR


def test_la_devise_se_lit_sur_les_valeurs(yahoo):
    """NPRRF, en yens, etait lue en dollars faute de devise au profil : +11 292 %."""
    yahoo[0].append(_comptes({"2026-03-31": {"OperatingRevenue": 660.0, "NetIncome": 1.0}}, "JPY"))
    assert libre.statements("NPRRF")["income"][2026]["reportedCurrency"] == "JPY"
    yahoo[0][:] = [_comptes({"2026-03-31": {"OperatingRevenue": 660.0}}, None)]
    assert libre.statements("Z")["income"][2026]["reportedCurrency"] == libre.DEVISE_INCONNUE
    assert libre.fx_to_usd(libre.DEVISE_INCONNUE) is None


def test_un_changement_de_devise_est_converti(yahoo):
    yahoo[0].append(_comptes({"2025-12-31": {"OperatingRevenue": 70.0, "NetIncome": 7.0},
                              "2024-12-31": {"OperatingRevenue": (100.0, "CAD"),
                                             "NetIncome": (10.0, "CAD")}}))
    inc = libre.statements("EPRX")["income"]
    assert inc[2024]["revenue"] == pytest.approx(70.0)


def test_un_exercice_presque_vide_n_est_pas_un_exercice(yahoo):
    plein = {"OperatingRevenue": 5.0, "NetIncome": 1.0, "TaxProvision": 1.0, "PretaxIncome": 2.0}
    yahoo[0].append(_comptes({"2025-12-31": plein, "2021-12-31": {"NetIncome": 1.0}}))
    assert set(libre.statements("X")["income"]) == {2025}


def test_reconstitutions_comptables():
    inc = {1: {"grossProfit": 3.0, "costOfRevenue": 7.0, "_revenu_exploitation": 9.0},
           2: {"_revenu_exploitation": 180.0, "interestExpense": 98.0, "incomeBeforeTax": 70.0}}
    bal = {1: {"_dette_et_location_courantes": 4.0, "longTermDebt": 6.0,
               "capitalLeaseObligationsCurrent": 1.0, "ordinarySharesOutstanding": 50.0}}
    libre._completer_lignes(inc, bal)
    assert inc[1]["revenue"] == 10.0                     # marge brute + cout des ventes
    assert inc[2]["revenue"] == 278.0                    # preteur : interets bruts
    assert inc[2]["operatingIncome"] == 168.0
    assert bal[1]["totalDebt"] == 10.0
    assert bal[1]["capitalLeaseObligationsCurrent"] == 0.0   # deja comprise
    assert inc[1]["weightedAverageShsOutDil"] == 50.0 and inc[1]["actions_de_cloture"]


def test_les_cours_se_lisent_par_lots(yahoo):
    yahoo[0].append(_Rep(200, {f"T{i}": {"timestamp": [86400, 172800], "close": [1.0, None]}
                               for i in range(45)}))
    libre.precharger_cours([f"T{i}" for i in range(45)])
    assert len(yahoo[1]) == 4                            # un temoin, puis trois lots
    assert max(len(p["symbols"].split(",")) for p in yahoo[1]) == 20
    assert libre.history_closes("T3") == [1.0]


def test_les_pays_sont_en_code_iso():
    pays = lambda n: libre.completer_screener({}, {"country": n})["country"]
    assert [pays(n) for n in ("China", "Switzerland", "United Kingdom")] == ["CN", "CH", "GB"]
    assert pays("Inconnu") is None


@pytest.mark.parametrize("cle", ["transport", "cours_non_recuperes"])
def test_une_panne_fait_refuser_la_fusion(monkeypatch, tmp_path, cle):
    import json
    import build_site_fmp as bs
    monkeypatch.setattr(bs, "US", tmp_path)
    syms = [f"T{i}" for i in range(100)]
    (tmp_path / "_shard_0.json").write_text(json.dumps(
        {"rows": [], "universe": 100, "fail": 100, "shard": 0, "n_shards": 1,
         "assignes": syms, "acheves": 100, cle: syms[:10]}), encoding="utf-8")
    with pytest.raises(bs.ShardManquant, match="panne du fournisseur"):
        bs.combine_shards(1)


def test_la_dette_a_douze_mois_se_deduit():
    bal = {1: {"totalDebt": 10.0, "_dette_longue_et_location": 7.0, "totalAssets": 50.0},
           2: {"totalAssets": 50.0}, 3: {}}
    bal[4] = {"totalAssets": 50.0}
    libre._completer_lignes({2: {}, 4: {"interestExpense": 1.0}}, bal)
    assert bal[4].get("totalDebt") is None               # des interets : dette inconnue
    assert bal[1]["shortTermDebt"] == 3.0
    assert bal[2]["shortTermDebt"] == 0.0 and bal[2]["totalDebt"] == 0.0
    assert bal[3].get("shortTermDebt") is None           # bilan absent : rien a deduire


def _faits(annees, actif=100.0):
    f = lambda a, v, flux: {"form": "10-K", "end": f"{a}-12-31", "filed": f"{a + 1}-02-01",
                            "val": v, **({"start": f"{a}-01-01"} if flux else {})}
    u = lambda v, flux: {"units": {"USD": [f(a, v + a - 2020, flux) for a in annees]}}
    trimestre = {"form": "10-K", "start": "2021-10-01", "end": "2021-12-31",
                 "filed": "2022-02-01", "val": 1.0}
    ni = u(5.0, True)
    ni["units"]["USD"].append(trimestre)
    return {"facts": {"us-gaap": {"NetIncomeLoss": ni, "Assets": u(actif, False),
                                  "Revenues": u(50.0, True),
                                  "PaymentsToAcquirePropertyPlantAndEquipment": u(3.0, True)}}}


def test_l_archive_sec_complete_sans_remplacer():
    from quantbench.data import sec_bloc
    sec = sec_bloc.etats_depuis_faits(_faits(range(2018, 2026)))
    assert sec["income"][2021]["netIncome"] == 6.0             # le trimestre est ignore
    assert sec["cashflow"][2020]["capitalExpenditure"] == -3.0
    yahoo = lambda: {"income": {a: {"netIncome": 5.0 + a - 2020, "reportedCurrency": "USD"}
                                for a in range(2022, 2026)},
                     "balance": {a: {"totalAssets": 100.0 + a - 2020}
                                 for a in range(2022, 2026)}, "cashflow": {}}
    e = sec_bloc.completer(yahoo(), sec)
    assert sorted(e["income"]) == list(range(2020, 2026))
    assert e["income"][2021]["source"] == "SEC" and "source" not in e["income"][2022]
    # Un autre emetteur sous le meme ticker, ou une autre devise : rien n'est ajoute.
    autre = sec_bloc.etats_depuis_faits(_faits(range(2018, 2026), actif=900.0))
    assert len(sec_bloc.completer(yahoo(), autre)["income"]) == 4
    cad = yahoo()
    cad["income"][2025]["reportedCurrency"] = "CAD"
    assert len(sec_bloc.completer(cad, sec)["income"]) == 4


def test_les_seances_sans_echange_gardent_leur_place():
    serie = [{"date": "2026-01-02", "close": 5.0}, {"date": "2026-01-07", "close": 6.0}]
    jours = ["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
    assert [x["close"] for x in libre._sans_trou(serie, jours)] == [5.0, 5.0, 5.0, 6.0, 6.0]
    assert libre._sans_trou([], jours) == []             # jamais cote : toujours rien


def test_les_comptes_d_epoque_ignorent_les_depots_ulterieurs():
    from quantbench.data import sec_bloc
    e = sec_bloc.etats_depuis_faits(_faits(range(2018, 2026)), jusqu_a="2024-12-31")
    assert max(e["income"]) == 2023                      # 2024 est depose en fevrier 2025
    assert e["income"][2023]["filingDate"] == "2024-02-01"


def test_le_cik_rend_les_liens_sec(yahoo, monkeypatch):
    yahoo[0].append(_comptes({"2025-12-31": {"OperatingRevenue": 5.0}}))
    vide = {"cik": 320193, "income": {}, "balance": {}, "cashflow": {}}
    monkeypatch.setattr(libre, "_etats_sec", lambda: {"AAPL": vide})
    assert libre.statements("AAPL")["income"][2025]["cik"] == 320193


def test_une_radiee_est_notee_sans_cours_et_comptee_perdue(monkeypatch):
    import valider_les_notes as v
    from quantbench.data import sec_bloc
    f = _faits(range(2015, 2026))
    g = f["facts"]["us-gaap"]
    g["StockholdersEquity"] = g["Assets"]
    g["NetCashProvidedByUsedInOperatingActivities"] = g["NetIncomeLoss"]
    g["WeightedAverageNumberOfDilutedSharesOutstanding"] = g["Revenues"]
    comptes = {"MORT": sec_bloc.etats_depuis_faits(f, jusqu_a="2024-12-17")}
    monkeypatch.setattr(v.fmp, "history_ohlcv", lambda *a, **k: pytest.fail("cours demandes"))
    monkeypatch.setattr(v.fmp, "fx_to_usd", lambda d: 1.0)
    r = v.evaluer("MORT", {"exchange": "NYSE", "name": "Mort"}, "2024-12-17",
                  {"MORT": {"date": "2025-06-01"}}, comptes=comptes)
    assert r and r["issue"] == "radiee" and r["rendement"] == -1.0 and r["grade"]


def test_l_univers_prepare_evite_tout_appel(monkeypatch, tmp_path):
    import json
    f = tmp_path / "u.json"
    f.write_text(json.dumps({"A": {"exchange": "NYSE"}, "B": {"exchange": "OTC"}}))
    monkeypatch.setenv("QUANTBENCH_UNIVERS", str(f))
    monkeypatch.setattr(libre, "_ecran", lambda *a: pytest.fail("appel a Yahoo"))
    assert set(libre.screener(("NYSE",))) == {"A"}
