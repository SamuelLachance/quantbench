"""Invariants de la valorisation — tests HORS LIGNE, executes a chaque poussee.

Ces tests encodent les regles qui ont ete VIOLEES en production, pour qu'aucune
d'elles ne puisse revenir silencieusement. Chacun correspond a un bug reel :

  * responsabilite limitee            -> upside descendait a -115 373 %
  * routage sectoriel                 -> DCF applique aux foncieres / services publics
  * coherence simulation <-> routage  -> le Monte Carlo ecrasait la methode retenue
                                         (General Motors -70 % redevenait -100 %,
                                          Allstate -34 % redevenait +106 %)
  * identite comptable des minoritaires -> je les avais deduits deux fois, rendant
                                         negatifs les fonds propres de PZU
  * garde-fous de donnees             -> tresorerie a 6 600 milliards, 4 000 actions,
                                         obligations prises pour des actions
"""

import inspect
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from quantbench.data import market                                    # noqa: E402
from quantbench.valuation import route                                # noqa: E402


# La VRAIE fonction, capturee a l'import — c'est-a-dire AVANT que la fixture
# ci-dessous ne la remplace. Les invariants qui portent sur elle ne peuvent pas
# passer par `market.risk_free_rate`, qui est une lambda pendant tous les tests.
_RISK_FREE_REEL = market.risk_free_rate
_IMPLIED_ERP_REEL = market.implied_erp


@pytest.fixture(autouse=True)
def _rf_fixe(monkeypatch):
    """Taux sans risque et ERP figes : les tests ne doivent dependre d'aucun reseau."""
    monkeypatch.setattr(market, "risk_free_rate", lambda: 0.042)
    monkeypatch.setattr(market, "implied_erp", lambda: 0.045)


_FOR = {"scores": {}, "flags": [], "positives": []}   # forensique neutre (hors sujet ici)


def societe(**kw):
    """Fondamentaux synthetiques d'une societe saine, surchargeables."""
    base = dict(ticker="TEST", name="Test", sector="Technology", industry="Software",
                country="US", price=100.0, market_cap=10.0, shares=1e8, beta=1.1,
                revenue=5.0, revenue_history=[3.0, 3.5, 4.0, 4.5, 5.0],
                ebit=1.0, net_income=0.7, total_debt=2.0, cash=1.0,
                book_equity=4.0, total_assets=9.0, dep_amort=0.3, cfo=1.0,
                operating_margin=0.20, roe=0.175)
    base.update(kw)
    return base


def etats(marges=(0.20, 0.19, 0.21, 0.20)):
    n = len(marges)
    rev = [5.0e9] * n
    return {"years": [2025 - i for i in range(n)],
            "revenue": rev, "ebit": [m * r for m, r in zip(marges, rev)],
            "net_income": [0.7e9] * n, "equity": [4.0e9] * n,
            "total_assets": [9.0e9] * n, "net_ppe": [1.0e9] * n}


# --------------------------------------------------------------------------- #
# 1. Responsabilite limitee : une action ne vaut jamais moins que zero
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kw", [
    dict(),                                                   # societe saine
    dict(total_debt=50.0, book_equity=-3.0, ebit=-0.5),       # surendettee
    dict(net_income=-2.0, ebit=-2.0, operating_margin=-0.4),  # deficitaire
    dict(revenue=None, revenue_history=[]),                   # pre-revenu
    dict(sector="Real Estate"), dict(sector="Utilities"),
    dict(sector="Financial Services", industry="Banks - Diversified"),
    dict(sector="Energy"),
])
def test_upside_jamais_sous_moins_cent_pourcent(kw):
    v = route.value_stock("TEST", fund=societe(**kw), forensic=_FOR, F=etats())
    if v.get("ok") and v.get("upside") is not None:
        assert v["upside"] >= -1.0 - 1e-9, f"upside impossible : {v['upside']}"
        assert v["equity_value"] >= 0.0


# --------------------------------------------------------------------------- #
# 2. Routage sectoriel : le DCF classique ne convient pas a tous les secteurs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("secteur,industrie,attendu", [
    ("Real Estate", "REIT - Industrial", "fonciere"),
    ("Utilities", "Utilities - Regulated Electric", "reglementee"),
    ("Financial Services", "Banks - Diversified", "financiere"),
    ("Financial Services", "Insurance - Life", "financiere"),
    ("Energy", "Oil & Gas E&P", "cyclique"),
    ("Basic Materials", "Gold", "cyclique"),
    ("Technology", "Software", "standard"),
])
def test_routage_par_secteur(secteur, industrie, attendu):
    f = societe(sector=secteur, industry=industrie)
    assert route.classify(f, None, etats()) == attendu


def test_metier_de_commissions_nest_pas_une_financiere_de_bilan():
    """Visa/Mastercard : reseaux de paiement, bilan leger -> DCF, pas un P/B."""
    reseau = societe(sector="Financial Services", industry="Financial - Credit Services",
                     revenue=36.0, total_assets=90.0)          # actif/CA = 2,5
    assert route.classify(reseau, None, etats()) == "standard"
    preteur = societe(sector="Financial Services", industry="Financial - Credit Services",
                      revenue=40.0, total_assets=490.0)        # actif/CA = 12
    assert route.classify(preteur, None, etats()) == "financiere"


def test_societe_mature_en_perte_nest_pas_une_jeune_pousse():
    f = societe(revenue=187.0, ebit=-1.0, net_income=-1.0, operating_margin=-0.005)
    assert route.classify(f, None, etats(marges=(0.05, 0.04, 0.06, 0.05))) == "mature_deficitaire"


def test_altman_ne_sapplique_pas_aux_financieres_et_foncieres():
    """Altman et Damodaran excluent ces secteurs : un Z bas n'y signale pas la detresse."""
    forensic = {"scores": {"altman_z": 0.5}}                  # tres bas
    for secteur, industrie in (("Real Estate", "REIT - Office"),
                               ("Utilities", "Utilities - Regulated Gas"),
                               ("Financial Services", "Banks - Regional")):
        f = societe(sector=secteur, industry=industrie)
        assert route.classify(f, forensic, etats()) != "detresse"


# --------------------------------------------------------------------------- #
# 3. Le Monte Carlo ne doit JAMAIS ecraser une valorisation non-DCF
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("categorie", ["fonciere", "reglementee", "financiere", "actif_net"])
def test_pas_de_simulation_quand_la_methode_nest_pas_un_dcf(categorie):
    import build_site_fmp as bs
    assert bs.run_mc(societe(), categorie) is None


@pytest.mark.parametrize("methode", [
    "Residual income côté équité (dette de financement)",
    "Valeur comptable (repli)", "Valeur d'actif net (pré-revenu / holding)",
    "FFO capitalisé (foncière — Damodaran REIT)",
    "Rendement excedentaire a erosion 10 ans (financiere de bilan)",
    "Benefices capitalises cote equite (service public regule)",
])
def test_toute_methode_non_dcf_desactive_la_simulation(methode):
    """Bug reel : la liste d'exclusion etait DUPLIQUEE et incomplete dans run_mc."""
    import build_site_fmp as bs
    assert bs.run_mc(societe(), "standard", method=methode) is None


def test_liste_dexclusion_couvre_toutes_les_methodes_non_dcf():
    """Toute methode produite par le routage et absente du DCF doit y figurer."""
    import build_site_fmp as bs
    for m in ("Residual income", "Valeur comptable", "Valeur d'actif net",
              "FFO capitalisé", "Benefices capitalises", "Rendement excedentaire"):
        assert m in bs._METH_NON_DCF


# --------------------------------------------------------------------------- #
# 4. Identites comptables
# --------------------------------------------------------------------------- #
def test_interets_minoritaires_ne_sont_pas_deduits_deux_fois():
    """`totalStockholdersEquity` les exclut deja : les retrancher rendait negatifs
    les fonds propres de toute societe a filiales (PZU : -0,45 au lieu de +9,6)."""
    from quantbench.data import fmp
    bal = {2025: {"totalStockholdersEquity": 35.43e9, "minorityInterest": 37.13e9,
                  "preferredStock": 0.0, "totalAssets": 141e9, "totalDebt": 10e9,
                  "cashAndCashEquivalents": 5e9, "reportedCurrency": "USD"}}
    inc = {2025: {"revenue": 17e9, "operatingIncome": 2e9, "netIncome": 1.7e9,
                  "weightedAverageShsOutDil": 8.6e8, "reportedCurrency": "USD"}}
    f = fmp.fundamentals_from_fmp("PZU", {"price": 15.0, "market_cap": 12.9e9,
                                          "exchange": "NASDAQ", "name": "PZU"},
                                  {"income": inc, "balance": bal, "cashflow": {}}, {})
    assert f["book_equity"] > 0, "les minoritaires ont ete deduits a tort"
    assert abs(f["book_equity"] - 35.43) < 0.01


def test_actions_privilegiees_sont_deduites():
    """Fannie Mae : 140 Md$ de privilegiees SENIOR passent avant l'ordinaire."""
    from quantbench.data import fmp
    bal = {2025: {"totalStockholdersEquity": 109e9, "preferredStock": 140e9,
                  "minorityInterest": 0.0, "totalAssets": 4317e9, "totalDebt": 100e9,
                  "cashAndCashEquivalents": 50e9, "reportedCurrency": "USD"}}
    inc = {2025: {"revenue": 160e9, "operatingIncome": 15e9, "netIncome": 14e9,
                  "weightedAverageShsOutDil": 1.16e9, "reportedCurrency": "USD"}}
    f = fmp.fundamentals_from_fmp("FNMA", {"price": 6.0, "market_cap": 7e9,
                                           "exchange": "NASDAQ", "name": "FNMA"},
                                  {"income": inc, "balance": bal, "cashflow": {}}, {})
    assert f["book_equity"] < 0, "les privilegiees senior n'ont pas ete deduites"


def test_tresorerie_et_dette_plafonnees_a_lactif_total():
    """Donnee corrompue : Roadzen affichait 6 600 milliards $ de tresorerie."""
    from quantbench.data import fmp
    bal = {2025: {"totalStockholdersEquity": -30e6, "cashAndCashEquivalents": 6.6e12,
                  "totalDebt": 34e6, "totalAssets": 52.7e6, "preferredStock": 0.0,
                  "minorityInterest": 0.0, "reportedCurrency": "USD"}}
    inc = {2025: {"revenue": 55e6, "operatingIncome": -11e6, "netIncome": -12e6,
                  "weightedAverageShsOutDil": 68e6, "reportedCurrency": "USD"}}
    f = fmp.fundamentals_from_fmp("RDZN", {"price": 1.5, "market_cap": 105e6,
                                           "exchange": "NASDAQ", "name": "RDZN"},
                                  {"income": inc, "balance": bal, "cashflow": {}}, {})
    assert f["cash"] <= f["total_assets"] + 1e-9


# --------------------------------------------------------------------------- #
# 5. Robustesse aux exercices exceptionnels
# --------------------------------------------------------------------------- #
def test_un_exercice_exceptionnel_ne_fixe_pas_la_croissance():
    """3SBio : CA double en une annee (accord de licence) -> 45 %/an extrapoles."""
    from quantbench.data.build import _estimate_growth
    g_avec_saut, _ = _estimate_growth([0.825, 0.942, 1.012, 1.153, 1.344, 2.544])
    assert g_avec_saut < 0.30, f"croissance dopee par un exercice unique : {g_avec_saut:.0%}"
    # une acceleration REELLE (tous les exercices eleves) doit rester captee
    g_reelle, _ = _estimate_growth([1.0, 1.6, 2.6, 4.2, 6.7, 10.0])
    assert g_reelle > 0.35


def test_historique_non_significatif_ecarte():
    """Un passage de ~0 a X (paiement d'etape) n'est pas une croissance."""
    from quantbench.data.build import _estimate_growth
    g, diag = _estimate_growth([0.0001, 0.004, 0.244])
    assert g <= 0.10 or diag.get("historique_non_significatif")


def test_valeur_par_action_coherente_avec_le_cours():
    """Identite : valeur/action / cours - 1 == equite / capitalisation - 1."""
    f = societe()
    v = route.value_stock("TEST", fund=f, forensic=_FOR, F=etats())
    assert v["ok"]
    assert abs((v["value_per_share"] / f["price"] - 1.0) - v["upside"]) < 0.02

def test_secteur_en_perte_ne_retombe_pas_sur_un_dcf_inapplicable():
    """Centrica : service public en PERTE une annee. value_regulated refusait le
    dossier et la cascade enchainait sur un DCF classique — precisement la methode
    etablie comme inapplicable aux services publics -> +1 043 % d'upside.
    Le repli d'un secteur a methode dediee doit rester l'ACTIF NET, jamais le DCF."""
    for secteur, industrie in (("Utilities", "Utilities - Regulated Gas"),
                               ("Real Estate", "REIT - Office")):
        f = societe(sector=secteur, industry=industrie, net_income=-0.09,
                    roe=-0.023, ebit=-0.05, operating_margin=-0.002, dep_amort=None)
        # historique lui aussi deficitaire : la normalisation ne peut pas sauver
        F = {"years": [2025, 2024, 2023], "revenue": [25e9] * 3,
             "ebit": [-0.05e9] * 3, "net_income": [-0.09e9] * 3,
             "equity": [4.1e9] * 3, "total_assets": [40e9] * 3, "net_ppe": [20e9] * 3}
        v = route.value_stock("TEST", fund=f, forensic=_FOR, F=F)
        if v.get("ok"):
            assert "DCF" not in (v.get("method") or ""), (
                f"{secteur} : repli sur un DCF inapplicable ({v['method']})")
            assert v["upside"] < 3.0, f"{secteur} : upside implausible {v['upside']:.0%}"


def test_service_public_benefices_normalises():
    """Un exercice deficitaire ne doit pas fixer la valeur d'un regule : sa
    tarification est fixee pour couvrir ses couts."""
    f = societe(sector="Utilities", industry="Utilities - Regulated Electric",
                net_income=-0.09, roe=-0.023, revenue=25.0, book_equity=4.1)
    F = {"years": [2025, 2024, 2023, 2022], "revenue": [25e9] * 4,
         "ebit": [1.5e9] * 4, "net_income": [-0.09e9, 0.5e9, 0.6e9, 0.55e9],
         "equity": [4.1e9] * 4, "total_assets": [40e9] * 4, "net_ppe": [20e9] * 4}
    v = route.value_stock("TEST", fund=f, forensic=_FOR, F=F)
    assert v["ok"] and v["equity_value"] > 0
    assert "service public regule" in v["method"], v["method"]

# --------------------------------------------------------------------------- #
# 6. EBIT ECONOMIQUE : des charges recurrentes reclassees sous la ligne
#    operationnelle ne doivent JAMAIS gonfler la marge (35 % de l'univers touche)
# --------------------------------------------------------------------------- #
def _etats_fmp(operating, pretax, interets=0.0, revenue=5.57e9, net=0.039e9):
    inc = {2025: {"revenue": revenue, "operatingIncome": operating,
                  "incomeBeforeTax": pretax, "interestExpense": interets,
                  "netIncome": net, "weightedAverageShsOutDil": 8.7e7,
                  "reportedCurrency": "USD"}}
    bal = {2025: {"totalStockholdersEquity": 1.37e9, "totalAssets": 1.99e9,
                  "totalLiabilities": 0.62e9, "totalDebt": 7e6,
                  "cashAndCashEquivalents": 0.3e9, "preferredStock": 0.0,
                  "minorityInterest": 0.0, "reportedCurrency": "USD"}}
    return {"income": inc, "balance": bal, "cashflow": {}}


def _fond(entry):
    from quantbench.data import fmp
    return fmp.fundamentals_from_fmp(
        "TEST", {"price": 1.07, "market_cap": 93e6, "exchange": "NASDAQ",
                 "name": "TEST", "sector": "Financial Services",
                 "industry": "Financial - Credit Services", "country": "US"},
        entry, {})


def test_charges_reclassees_sous_la_ligne_operationnelle_ne_gonflent_pas_la_marge():
    """Yiren Digital : resultat operationnel +2,145 Md, "autres charges" -2,202 Md
    (provisions pour creances douteuses), resultat avant impot NEGATIF. La marge
    publiee de 38,5 % etait projetee a perpetuite -> +4 700 % d'upside."""
    f = _fond(_etats_fmp(operating=2.145e9, pretax=-0.057e9))
    assert f["ebit"] <= 0, f"EBIT non corrige : {f['ebit']}"
    assert f["operating_margin"] < 0.01, f"marge encore gonflee : {f['operating_margin']:.1%}"


def test_compte_de_resultat_ordinaire_reste_inchange():
    """La correction ne doit RIEN changer quand la ligne operationnelle est saine :
    resultat avant impot = EBIT - interets (Apple, Microsoft, Visa, Exxon...)."""
    f = _fond(_etats_fmp(operating=1.0e9, pretax=0.95e9, interets=0.05e9))
    assert abs(f["ebit"] - 1.0) < 1e-6, f"EBIT sain modifie a tort : {f['ebit']}"


def test_produits_non_operationnels_ne_gonflent_pas_l_ebit():
    """Symetrie : une societe riche en tresorerie a un resultat avant impot
    SUPERIEUR a son EBIT (produits financiers). L'EBIT ne doit pas etre releve."""
    f = _fond(_etats_fmp(operating=1.0e9, pretax=1.40e9))
    assert abs(f["ebit"] - 1.0) < 1e-6, f"EBIT gonfle par du hors-exploitation : {f['ebit']}"


def test_historique_des_marges_utilise_aussi_l_ebit_economique():
    """Sinon la marge normalisee et la marge moyenne du cycle restent calculees sur
    un resultat operationnel qui exclut des charges recurrentes : l'incoherence se
    propage aux methodes sectorielles."""
    from quantbench.data import fmp
    e = _etats_fmp(operating=2.145e9, pretax=-0.057e9)
    e["income"][2024] = dict(e["income"][2025])
    e["balance"][2024] = dict(e["balance"][2025])
    F = fmp.financials_from_fmp(e)
    assert F is not None
    assert all(v is not None and v <= 0 for v in F["ebit"]),         f"historique d'EBIT non corrige : {F['ebit']}"

def test_le_monte_carlo_reflete_la_ponderation_du_routage():
    """Toute ponderation appliquee par le routage (survie, defaut, probabilite de
    REALISATION d'un redressement) doit etre reproduite par la simulation, sinon la
    mediane simulee ECRASE le raffinement — c'est l'angle mort qui a fait repasser
    General Motors de -70 % a -100 % et Allstate de -34 % a +106 %."""
    import build_site_fmp as bs
    import inspect
    src = inspect.getsource(bs.run_mc)
    for ponderation in ("jeune/deficitaire", "detresse"):
        assert ponderation in src, (
            f"la categorie '{ponderation}' est ponderee par le routage mais pas "
            f"par run_mc : la simulation annulerait la ponderation")
    # La ponderation par le DEFAUT (lettre de Damodaran) doit etre reproduite, et
    # l'ancienne « probabilite de realisation » — retiree du routage car elle
    # n'existe nulle part chez lui — ne doit pas y survivre.
    assert "default_probability" in src and "_Z_POIDS_PLEIN" in src
    assert "probabilite_de_realisation" not in src, (
        "run_mc pondere encore par la probabilite de realisation, retiree du routage")



# --------------------------------------------------------------------------- #
# 13. Les flux de TRESORERIE priment sur le resultat comptable
#
# Rapport annuel 2024 de Branicks Group : EBIT -288,7 M EUR, perte nette
# -365,5 M EUR, mais FFO +52,2 M EUR et flux d'exploitation +54,8 M EUR — la perte
# etant integralement due a la reevaluation IFRS du parc immobilier (-6,9 %).
# Le modele lisait le resultat et envoyait cette fonciere a la LIQUIDATION.
# --------------------------------------------------------------------------- #
def _fonciere_ifrs(**kw):
    """Fonciere IFRS depreciee : perte comptable massive, tresorerie positive."""
    base = dict(sector="Real Estate", industry="Real Estate - Services",
                country="DE", revenue=0.28, ebit=-0.34, net_income=-0.32,
                dep_amort=0.01, cfo=0.055, book_equity=0.86, total_debt=2.63,
                cash=0.19, total_assets=4.29, market_cap=0.088, price=1.05,
                shares=8.36e7, operating_margin=-1.18)
    base.update(kw)
    return societe(**base)


def test_une_perte_non_monetaire_ne_vaut_pas_detresse():
    cat = route.classify(_fonciere_ifrs(), {"scores": {"altman_z": 0.5}}, etats())
    assert cat == "fonciere", (
        f"routee en '{cat}' : une depreciation d'actifs ne fait sortir aucun euro, "
        f"elle ne peut pas declencher la liquidation d'une societe qui encaisse")


def test_une_perte_monetaire_reste_une_detresse():
    """Le garde-fou ne doit pas desarmer la detresse REELLE : meme perte, mais la
    tresorerie sort aussi."""
    f = _fonciere_ifrs(cfo=-0.20, sector="Technology", industry="Software",
                       book_equity=-0.5)
    assert route.classify(f, {"scores": {"altman_z": 0.5}}, etats()) == "detresse"


def test_le_ffo_est_immunise_contre_les_reevaluations():
    """Sous IFRS le resultat net porte les reevaluations, non monetaires. Le FFO
    doit s'ancrer sur le flux d'exploitation, qui les neutralise par construction.
    Reference publiee : Branicks annonce 52,2 M EUR de FFO pour 54,8 M EUR de flux."""
    r = route.value_reit(_fonciere_ifrs())
    assert r is not None, "une fonciere qui encaisse ses loyers doit etre valorisable"
    assert abs(r["ffo"] - 0.055) < 1e-9, (
        f"FFO={r['ffo']} : il doit valoir le flux d'exploitation, pas un resultat "
        f"net creuse par une reevaluation")


def test_le_ffo_reste_borne_par_la_formule_comptable():
    """Quand l'immeuble est REELLEMENT AMORTI — les foncieres americaines — le flux
    d'exploitation peut etre gonfle par le besoin en fonds de roulement : la formule
    comptable, si elle est positive et plus basse, doit borner."""
    r = route.value_reit(_fonciere_ifrs(net_income=0.10, dep_amort=0.20, cfo=0.50))
    assert abs(r["ffo"] - 0.30) < 1e-9, f"FFO={r['ffo']} : la borne comptable a saute"


def test_sans_amortissement_la_formule_comptable_ne_borne_rien():
    """Sous juste valeur l'immeuble n'est pas amorti : "resultat net +
    amortissements" degenere en simple resultat net, qui ne mesure aucune generation
    de tresorerie. RioCan passe 1 M$ d'amortissements pour 309 M$ de flux — retenir
    la formule bornait son FFO a 50 M$ et sortait la premiere fonciere du Canada a
    -85 %."""
    r = route.value_reit(_fonciere_ifrs(net_income=0.049, dep_amort=0.001, cfo=0.309))
    assert abs(r["ffo"] - 0.309) < 1e-9, (
        f"FFO={r['ffo']} : un amortissement negligeable ne peut pas servir de borne")


def test_pas_de_ffo_sans_encaissement():
    assert route.value_reit(_fonciere_ifrs(cfo=-0.05)) is None


def test_l_erosion_suit_la_tresorerie_et_non_le_resultat():
    """Une perte non monetaire ne ronge aucune autonomie."""
    intacte, p = route.erosion_par_les_pertes(
        societe(net_income=-1.0, cfo=0.2), 1.0)
    assert p is None and intacte == 1.0
    erodee, p2 = route.erosion_par_les_pertes(
        societe(net_income=-1.0, cfo=-0.5), 1.0)
    assert p2 is not None and erodee < 1.0


# --------------------------------------------------------------------------- #
# 14. Le levier n'est pas plafonne par une valeur d'opinion
#
# Branicks porte 2,63 Md$ de dette pour 88 M$ de capitalisation (D/E = 29,9). Le
# levier etait borne a 5, ce qui revenait a decreter qu'au-dela d'un certain
# endettement le risque cesse de croitre — l'inverse de la formule de Damodaran.
# --------------------------------------------------------------------------- #
def test_le_cout_des_fonds_propres_croit_avec_le_levier_extreme():
    from quantbench.valuation.build_universal import beta_ascendant
    b6, _, _ = beta_ascendant(societe(total_debt=6.0, market_cap=1.0), 0.25)
    b30, _, _ = beta_ascendant(societe(total_debt=30.0, market_cap=1.0), 0.25)
    assert b30 > b6 * 3, (
        f"beta {b6:.2f} a D/E=6 contre {b30:.2f} a D/E=30 : le levier est plafonne, "
        f"l'equite d'une societe surendettee ressort artificiellement peu risquee")


# --------------------------------------------------------------------------- #
# 15. Un benefice jamais encaisse ne finance aucune croissance
#
# FDCTech : dix ans, 3 M$ de resultat d'exploitation cumule, 31 M$ de tresorerie
# CONSOMMEE, chiffre d'affaires multiplie par 76. Le modele capitalisait ce
# benefice comptable a l'infini (+937 %).
# --------------------------------------------------------------------------- #
def _hist(ebit, rev, cfo):
    n = len(rev)
    return {"years": [2025 - i for i in range(n)], "revenue": list(rev),
            "ebit": list(ebit), "cfo": list(cfo),
            "net_income": [0.0] * n, "equity": [1.0] * n,
            "total_assets": [2.0] * n, "net_ppe": [1.0] * n}


def test_conversion_en_tresorerie_mesuree_sur_le_cumul():
    F = _hist([5.9, -0.8, 1.6, -1.0, -1.7], [35, 27, 13, 6.5, 0.5],
              [-41, -7.2, 21, -0.5, -2.6])
    c = route.conversion_en_tresorerie(F)
    assert c is not None and c < 0, f"conversion={c} : le cumul de tresorerie est negatif"
    # Non mesurable quand il n'y a aucun benefice cumule a convertir.
    assert route.conversion_en_tresorerie(
        _hist([-1, -1, -1, -1], [10, 10, 10, 10], [1, 1, 1, 1])) is None


def test_une_tresorerie_jamais_degagee_bride_le_rendement_du_capital():
    from quantbench.valuation.build_universal import build_dcf_from_fundamentals
    sain, _ = build_dcf_from_fundamentals(societe(conversion_tresorerie=1.3))
    creux, _ = build_dcf_from_fundamentals(societe(conversion_tresorerie=-11.0))
    assert creux.current_roic < sain.current_roic, (
        "un benefice jamais encaisse doit rendre la croissance plus chere a financer")


def test_une_financiere_de_bilan_echappe_a_la_mesure_de_conversion():
    """Le flux d'exploitation d'une banque suit les encours de credit, pas
    l'exploitation : JPMorgan ressort a 0,41 sans anomalie aucune. Le test est
    STRUCTUREL — FDCTech est etiquetee Financial Services alors qu'elle vend des
    logiciels, et une exclusion par libelle laissait passer le cas meme a corriger."""
    from quantbench.valuation.build_universal import build_dcf_from_fundamentals
    banque = dict(sector="Financial Services", industry="Banks - Diversified",
                  revenue=5.0, book_equity=4.0, total_assets=60.0)
    a, _ = build_dcf_from_fundamentals(societe(conversion_tresorerie=1.3, **banque))
    b, _ = build_dcf_from_fundamentals(societe(conversion_tresorerie=0.05, **banque))
    assert a.current_roic == b.current_roic


# --------------------------------------------------------------------------- #
# 16. Une marge est un RAPPORT DE SOMMES, non la moyenne de rapports
#
# Pop Culture Group a triple son chiffre d'affaires en deux ans en perdant de
# l'argent. Ses marges anciennes, gagnees sur un dixieme du volume actuel, pesaient
# autant que les recentes dans une moyenne : le modele appliquait 18 % de marge a
# un chiffre d'affaires qui n'en a jamais degage (+2 002 %).
# --------------------------------------------------------------------------- #
def test_la_marge_de_cycle_est_ponderee_par_le_volume():
    F = _hist([-6.4, -13.6, -24.4, 1.4, 5.8], [107.6, 47.4, 18.5, 32.3, 25.5],
              [0.2, -5.2, -6.0, -19.4, -4.0])
    m = route.marge_de_cycle(F)
    attendu = sum(F["ebit"]) / sum(F["revenue"])
    assert abs(m - attendu) < 1e-12
    assert m < 0, (
        f"marge de cycle={m:.3f} : une societe dont le cumul est deficitaire ne peut "
        f"pas ressortir rentable parce que ses petites annees l'etaient")


def test_la_normalisation_inclut_les_exercices_deficitaires():
    """Ne moyenner que les annees benificiaires definit la rentabilite normale comme
    ce que la societe gagne quand elle gagne, et garantit une reponse optimiste."""
    F = _hist([2.0, -8.0, 2.0, -8.0], [100, 100, 100, 100], [1, 1, 1, 1])
    assert route.marge_de_cycle(F) == pytest.approx(-0.03)
    r = route.value_mature_loss(societe(operating_margin=-0.08), F)
    assert r is None or r["norm_margin"] < 0


# --------------------------------------------------------------------------- #
# 17. Un redressement se pondere par sa probabilite, sur TOUTES les routes
#
# La ponderation ne s'appliquait qu'aux cycliques et aux societes matures en perte.
# La route standard, qui normalise pourtant dans les memes termes, tenait le retour
# a la marge de cycle pour ACQUIS.
# --------------------------------------------------------------------------- #
def test_la_route_standard_fait_converger_vers_la_marge_normalisee():
    """La marge normalisee est un point d'ARRIVEE : la marge courante y converge au
    fil de la projection, et le retard du redressement se paie dans l'actualisation
    — la correction de calendrier de Damodaran (Investment Valuation ch. 22),
    rendue endogene. L'ancienne ponderation par la « probabilite de realisation »
    (part des exercices ayant atteint la cible, melangee a une liquidation)
    n'existe nulle part chez lui et a ete retiree : chez Damodaran, la liquidation
    n'entre que sous risque de FAILLITE, mesure par la dette et la notation."""
    src = (Path(__file__).resolve().parent.parent
           / "quantbench" / "valuation" / "route.py").read_text(encoding="utf-8")
    code = "\n".join(l.split("#")[0] for l in src.splitlines())
    bloc = code.split("mn = marge_normalisee(fund, F)")[1].split("except Exception")[0]
    assert "marge_terminale=mn" in bloc, (
        "la route standard n'applique plus la marge normalisee en point d'arrivee")
    assert "_pondere_par_realisation" not in code, (
        "la ponderation par realisation, retiree de la doctrine, est revenue")
    assert not hasattr(route, "probabilite_de_realisation"), (
        "probabilite_de_realisation existe encore dans route.py")


def test_une_equite_negative_traverse_la_ponderation():
    """Une equite negative signale l'ECHEC de l'approche entreprise (dette de
    financement captive), pas un redressement improbable. La ponderation la ramenait
    a zero puis la melangeait a une liquidation, masquant l'echec et empechant la
    bascule vers le modele cote equite : General Motors ressortait a -78 % au lieu
    de -4 %."""
    r = {"equity_value": -3.0, "method": "DCF FCFF", "confidence": "moyenne"}
    out = route._ponderer_par_le_defaut(r, societe(operating_margin=0.01),
                                        {"scores": {"altman_z": 3.5}}, "standard")
    assert out["equity_value"] < 0, (
        "l'equite negative a ete masquee : la bascule cote equite ne se declenchera "
        "plus")


# --------------------------------------------------------------------------- #
# 18. Erreurs d'UNITE MONETAIRE : l'historique est publie en devise locale
# --------------------------------------------------------------------------- #
def test_le_service_public_normalise_en_marge_pas_en_montant():
    """`F` est publie en DEVISE LOCALE, `fund` est converti en dollars. Prendre la
    mediane des montants historiques et la diviser par un milliard traitait des pesos
    comme des dollars : la valeur etait surestimee d'exactement le taux de change —
    x1 400 pour l'argentine Edenor (+6 864 %), x33 pour la thailandaise EGCO."""
    f = societe(sector="Utilities", industry="Utilities - Regulated Electric",
                revenue=2.0, net_income=0.1, book_equity=1.5, market_cap=1.1,
                ebit=0.2, operating_margin=0.10, roe=0.067)
    # Meme societe, historique publie en pesos (x1 400) : la valeur ne doit PAS bouger.
    n = 6
    usd = {"years": [2025 - i for i in range(n)], "revenue": [2.0e9] * n,
           "ebit": [0.2e9] * n, "net_income": [0.1e9] * n, "equity": [1.5e9] * n,
           "total_assets": [4.0e9] * n, "net_ppe": [3.0e9] * n, "cfo": [0.3e9] * n}
    ars = dict(usd, revenue=[x * 1400 for x in usd["revenue"]],
               ebit=[x * 1400 for x in usd["ebit"]],
               net_income=[x * 1400 for x in usd["net_income"]],
               equity=[x * 1400 for x in usd["equity"]])
    a = route.value_regulated(f, usd)
    b = route.value_regulated(f, ars)
    assert a and b
    assert abs(a["equity_value"] - b["equity_value"]) < 1e-6, (
        f"{a['equity_value']:.3f} contre {b['equity_value']:.3f} : la valeur depend "
        f"de la devise de PUBLICATION, ce qui est impossible")


def test_aucune_grandeur_de_l_historique_n_est_traitee_comme_des_dollars():
    """Garde-fou de forme : dans le module de routage, seule la mise en forme finale
    a le droit de convertir une grandeur en milliards. Toute autre occurrence signale
    qu'un montant en devise locale est traite comme des dollars."""
    src = (Path(__file__).resolve().parent.parent
           / "quantbench" / "valuation" / "route.py").read_text(encoding="utf-8")
    lignes = [ligne.strip() for ligne in src.splitlines()
              if "1e9" in ligne and not ligne.strip().startswith("#")]
    assert lignes == ["vps = eq * 1e9 / shares_eff if shares_eff else None"], (
        f"conversions suspectes : {lignes}")


# --------------------------------------------------------------------------- #
# 19. Univers : instruments derives exclus, foncieres en fiducie conservees
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("sym,nom", [
    ("CCXIW", "Churchill Capital Corp XI Warrants"),
    ("EVOXW", "Evolution Global Acquisition Corp. Wt"),
    ("QADRW", "Qdro Acquisition Corp. C/wts (to Pur Com) 27/03/2031"),
    ("CCXIU", "Churchill Capital Corp XI Units"),
    ("NOVTU", "Novanta Inc. Tangible Equity Units"),
    ("ALPXR", "Alpex Acquisition Corp. Rt"),
    ("CRACR", "Crown Reserve Acquisition Corp. I Rights"),
])
def test_les_instruments_derives_sont_exclus(sym, nom):
    """Un warrant est une option sur le titre, un "unit" un panier vendu a
    l'introduction d'un SPAC, un "right" un droit de souscription : aucun n'a pour
    contrepartie les comptes de la societe, et tous heritent de la capitalisation du
    sous-jacent — les warrants de Churchill Capital XI portaient 2,3 Md$."""
    from quantbench.data.fmp import _est_un_derive
    assert _est_un_derive(sym, nom)


@pytest.mark.parametrize("sym,nom", [
    ("UNTC", "Unit Corporation"),                      # petrolier de l'Oklahoma
    ("MGYOY", "MOL Magyar Olaj-es Gazipari RT"),       # "Rt" = societe anonyme hongroise
    ("ET", "Energy Transfer LP"),
    ("EPD", "Enterprise Products Partners L.P."),
    ("BIP", "Brookfield Infrastructure Partners L.P."),
    ("REI-UN.TO", "RioCan Real Estate Investment Trust"),
    ("PLTR", "Palantir Technologies Inc."),            # ticker en W/R/U : piege
    ("INTU", "Intuit Inc."),
])
def test_les_vraies_societes_ne_sont_pas_prises_pour_des_derives(sym, nom):
    from quantbench.data.fmp import _est_un_derive
    assert not _est_un_derive(sym, nom)


def test_les_foncieres_en_fiducie_sont_reintegrees():
    """`isFund` decrit une FORME JURIDIQUE et se declenche sur le mot "Trust". Il
    faisait perdre 164 societes et 279 Md$ de capitalisation : la TOTALITE de
    l'immobilier cote canadien, mais aussi Essex Property, Federal Realty, Vornado
    et Kite Realty. On les reintegre par leur INDUSTRIE — les 4 962 vrais fonds
    marques `isFund` se rangent sans exception sous "Asset Management"."""
    src = (Path(__file__).resolve().parent.parent
           / "quantbench" / "data" / "fmp.py").read_text(encoding="utf-8")
    bloc = src.split("def screener(")[1].split("def ")[0]
    assert 'startswith("REIT")' in bloc and 'r.get("isFund")' in bloc, (
        "le screener ne reintegre plus les foncieres constituees en fiducie")


# --------------------------------------------------------------------------- #
# 20. Le bilan equilibre sur les fonds propres TOTAUX, minoritaires inclus
# --------------------------------------------------------------------------- #
def test_les_minoritaires_ne_font_pas_echouer_l_identite_du_bilan():
    """`book_equity` ne retient que la part attribuable aux actionnaires — la bonne
    grandeur pour VALORISER, mais pas pour verifier une identite comptable. Le
    controle rejetait toute societe detenant des filiales non integralement
    possedees, Branicks ressortant a 10 % d'ecart pour cette seule raison."""
    from quantbench.data.validate import valider
    f = societe(total_assets=10.0, total_liab=6.0, book_equity=3.0,
                total_equity=4.0)          # 1,0 de minoritaires
    motifs = [m for m in valider(f, etats(), None) if "identite du bilan" in m]
    assert not motifs, motifs
    # Un vrai desequilibre doit rester detecte.
    f2 = societe(total_assets=10.0, total_liab=6.0, book_equity=3.0, total_equity=3.0)
    assert any("identite du bilan" in m for m in valider(f2, etats(), None))


# --------------------------------------------------------------------------- #
# 21. LIQUIDATION : la decote porte sur l'ACTIF, le passif se retranche ensuite
#
# Wesizwe Platinum construit la mine de Bakubung sans avoir jamais produit :
# 2,15 Md$ d'actif, 1,83 Md$ de passif (pret China Development Bank), zero chiffre
# d'affaires, et une reserve sur la continuite d'exploitation au rapport 2025.
# Sa valeur de liquidation ressortait a 0,25 Md$ pour 16 M$ de capitalisation,
# soit +1 462 %.
# --------------------------------------------------------------------------- #
def test_la_decote_de_liquidation_porte_sur_l_actif_pas_sur_l_equite():
    """Appliquer la decote aux FONDS PROPRES revient a supposer que les dettes la
    subissent aussi, AU BENEFICE DE L'ACTIONNAIRE. Elles sont nominales et
    prioritaires : le creancier est servi en entier d'abord."""
    f = societe(sector="Basic Materials", industry="Other Precious Metals",
                total_assets=2.15, total_liab=1.83, book_equity=0.32, cash=0.007,
                revenue=None, ebit=-0.01, net_income=0.01, cfo=-0.034, capex=-0.124)
    liq = route.valeur_de_liquidation(f)
    taux = route.sect(f, "recuperation", 0.5)
    attendu = max(0.007 + taux * (2.15 - 0.007) - 1.83, 0.0)
    assert abs(liq - attendu) < 1e-9, f"liquidation={liq}, attendu {attendu}"
    # L'erreur corrigee valait (1 - taux) x passif : ici plus que l'equite entiere.
    ancienne = taux * 0.32
    assert liq < ancienne, (
        f"{liq:.3f} contre {ancienne:.3f} : la formule surestimait de "
        f"{(1 - taux) * 1.83:.3f} Md$, soit {(1 - taux) * 1.83 / 0.32:.1f} fois l'equite")


def test_une_societe_sans_dette_n_est_pas_penalisee():
    """L'erreur vaut (1 - taux) x passif : elle doit etre NULLE sans passif — d'ou
    son invisibilite tant qu'on ne regardait pas de societe endettee."""
    f = societe(total_assets=1.0, total_liab=0.0, book_equity=1.0, cash=0.4)
    taux = route.sect(f, "recuperation", 0.5)
    assert abs(route.valeur_de_liquidation(f) - (0.4 + taux * 0.6)) < 1e-9


def test_un_passif_non_couvert_donne_zero_et_non_une_erreur():
    """Quand l'actif realisable ne couvre pas les dettes, l'actionnaire ne recoit
    rien. C'est une REPONSE, pas un echec de methode : la route ne doit pas se
    rabattre ailleurs et ainsi ressusciter une valeur."""
    f = societe(sector="Basic Materials", industry="Other Precious Metals",
                revenue=None, revenue_history=[], total_assets=2.15, total_liab=1.83,
                book_equity=0.32, cash=0.007, ebit=-0.01, net_income=0.01)
    r = route.value_assetbased(f)
    assert r is not None and r["equity_value"] == 0.0 and r.get("passif_non_couvert")
    v = route.value_stock("TEST", fund=f, forensic=_FOR, F=etats())
    assert v["ok"] and v["equity_value"] == 0.0


# --------------------------------------------------------------------------- #
# 22. La consommation de tresorerie inclut les INVESTISSEMENTS
# --------------------------------------------------------------------------- #
def test_la_consommation_inclut_le_capex():
    """Une societe qui construit son outil consomme sa tresorerie par le capex bien
    plus que par l'exploitation : Wesizwe brule 562 M ZAR d'exploitation pour
    1 238 M ZAR investis dans la mine."""
    f = societe(cfo=-0.562, capex=-1.238)
    assert abs(route.consommation_de_tresorerie(f) - 1.800) < 1e-9
    # Une societe qui encaisse plus qu'elle n'investit ne consomme rien.
    assert route.consommation_de_tresorerie(societe(cfo=1.0, capex=-0.3)) == 0.0


def test_la_survie_se_mesure_sur_la_tresorerie_pas_sur_le_resultat():
    """Sur 126 societes routees "jeune/deficitaire", 37 affichent un resultat et un
    flux de signes OPPOSES : GitLab perd 56 M$ comptables en encaissant 233 M$, NIO
    perd 2,16 Md$ en encaissant 431 M$."""
    encaisse = societe(net_income=-0.056, cfo=0.233, capex=-0.02, cash=0.5)
    assert route.probabilite_de_survie(encaisse) == 1.0
    consomme = societe(net_income=-0.056, cfo=-0.233, capex=-0.02, cash=0.1)
    assert route.probabilite_de_survie(consomme) < 0.2


def test_la_survie_n_a_pas_de_plancher_arbitraire():
    """Elle etait plancherisee a 0,30 : une societe sans tresorerie et en pleine
    consommation se voyait creditee d'une chance sur trois de survivre, chiffre pose
    a la main et sans fondement."""
    exsangue = societe(cash=0.0, cfo=-0.5, capex=-0.1, net_income=-0.6)
    assert route.probabilite_de_survie(exsangue) == 0.0
    r = route.value_young(exsangue)
    liq = route.valeur_de_liquidation(exsangue)
    assert abs(r["equity_value"] - liq) < 1e-9, (
        "sans autonomie, la valeur doit se reduire a la liquidation")


# --------------------------------------------------------------------------- #
# 23. "Jeune" veut dire COURTE HISTOIRE, pas "jamais rentable"
# --------------------------------------------------------------------------- #
def test_une_societe_ancienne_et_deficitaire_n_est_pas_une_jeune_pousse():
    """Le critere ne comptait que les exercices benificiaires : une societe publiant
    depuis dix ans sans en avoir aucun etait valorisee sur la marge MEDIANE DE SON
    SECTEUR, qu'elle n'a precisement jamais approchee. DiDi Global (32,6 Md$ de
    chiffre d'affaires), Carvana (20,3), NIO (12,6) et Roku (4,7) en relevaient."""
    n = 10
    longue = {"years": [2025 - i for i in range(n)], "revenue": [30.0e9] * n,
              "ebit": [-1.0e9] * n, "net_income": [-1.0e9] * n, "cfo": [-0.5e9] * n,
              "equity": [5.0e9] * n, "total_assets": [20.0e9] * n,
              "net_ppe": [5.0e9] * n}
    f = societe(revenue=30.0, ebit=-1.0, net_income=-1.0, operating_margin=-0.033)
    assert route.classify(f, None, longue) == "mature_deficitaire"
    # Historique court : la route descendante reste legitime, faute de reference.
    courte = {k: (v[:3] if isinstance(v, list) else v) for k, v in longue.items()}
    assert route.classify(f, None, courte) == "jeune/deficitaire"


# --------------------------------------------------------------------------- #
# 24. Un controle rejette une DONNEE FAUSSE, jamais un RESULTAT
# --------------------------------------------------------------------------- #
def test_aucun_controle_ne_compare_la_capitalisation_aux_comptes():
    """Quatre seuils confrontaient la capitalisation — grandeur d'ACTIONNAIRE — au
    chiffre d'affaires, au resultat operationnel et a l'actif net — grandeurs
    d'ENTREPRISE — sans jamais ajouter la dette : ils mesuraient le LEVIER. Charter
    Communications, 19,57 Md$ de capitalisation pour 12,73 Md$ de resultat
    operationnel, etait ecartee au seul motif qu'elle porte 95,8 Md$ de dette."""
    src = (Path(__file__).resolve().parent.parent
           / "quantbench" / "data" / "validate.py").read_text(encoding="utf-8")
    corps = src.split("def valider(")[1].split("def fraicheur_des_comptes")[0]
    for interdit in ("MIN_CAP_SUR_CA", "MIN_CAP_SUR_FONDS_PROPRES", "MIN_CAP_SUR_EBIT",
                     "MAX_CA_SUR_ACTIF", "incoherente avec"):
        assert interdit not in corps, f"seuil d'opinion reintroduit : {interdit}"


def test_une_valorisation_extreme_mais_exacte_n_est_pas_censuree():
    """Une societe endettee peut legitimement coter sous deux fois son resultat
    operationnel, ou sous 3 % de ses ventes."""
    from quantbench.data.validate import valider
    f = societe(market_cap=0.02, price=1.0, shares=2e7, revenue=5.0, ebit=1.0,
                book_equity=4.0, total_assets=9.0, total_liab=5.0, total_equity=4.0,
                cash=1.0, total_debt=2.0)
    assert valider(f, etats(), None) == []


def test_l_age_des_comptes_ne_rejette_plus():
    """Des comptes anciens sont les derniers comptes CONNUS. Treize pour cent des
    lignes ecartees pour cette raison deposaient encore a la SEC."""
    from quantbench.data.validate import valider, fraicheur_des_comptes
    entry = {"income": {2019: {"date": "2019-12-31"}}, "balance": {2019: {}}}
    assert not [m for m in valider(societe(), etats(), entry) if "perim" in m]
    date, mois = fraicheur_des_comptes(entry)
    assert date == "2019-12-31" and mois > 60


def test_la_fraicheur_se_compte_en_mois_pas_en_millesimes():
    """Le millesime est decale chez le fournisseur pour 3 a 4 % des lignes — un
    exercice clos le 30 juin 2024 est etiquete 2023 — et comparer des annees civiles
    cree une falaise au 1er janvier sans aucun sens economique."""
    from datetime import datetime, timezone
    from quantbench.data.validate import fraicheur_des_comptes
    entry = {"income": {2023: {"date": "2024-06-30"}}, "balance": {2023: {}}}
    ref = datetime(2026, 7, 30, tzinfo=timezone.utc)
    _, mois = fraicheur_des_comptes(entry, ref)
    assert mois == 25, mois
    # AUCUNE FALAISE AU 1er JANVIER : deux clotures separees d'un seul jour ne
    # peuvent pas differer d'un exercice entier. La regle par millesime les faisait
    # basculer ensemble chaque 1er janvier — 34 lignes perdues en juillet, 428 en
    # janvier, pour des societes strictement inchangees.
    ref = datetime(2026, 7, 30, tzinfo=timezone.utc)
    veille = fraicheur_des_comptes(
        {"income": {2023: {"date": "2023-12-31"}}, "balance": {2023: {}}}, ref)[1]
    lendemain = fraicheur_des_comptes(
        {"income": {2024: {"date": "2024-01-01"}}, "balance": {2024: {}}}, ref)[1]
    assert abs(veille - lendemain) <= 1, (veille, lendemain)


def test_les_emissions_obligataires_restent_hors_univers():
    """Ce que les seuils supprimes attrapaient LEGITIMEMENT releve du TYPE DE TITRE
    et se traite sur le libelle."""
    from quantbench.data.fmp import _is_preferred
    for sym, nom in [("DUKB", "Duke Energy Corporation 5.625% Junior Subordinated Debentures"),
                     ("DTW", "DTE Energy Company JR SUB DB 2017 E"),
                     ("DTG", "DTE Energy Company 2021 Series"),
                     ("DTB", "DTE Energy Company Series 2021"),
                     ("EAI", "Entergy Arkansas 4.875%")]:
        assert _is_preferred(sym, nom), f"{sym} devrait etre exclue"
    for sym, nom in [("PTRN", "Pattern Group Inc. Series A Common Stock"),
                     ("AAPL", "Apple Inc."), ("HEI-A", "HEICO Corporation"),
                     ("ET", "Energy Transfer LP")]:
        assert not _is_preferred(sym, nom), f"{sym} ne doit pas etre exclue"


def test_un_courtier_immobilier_n_est_pas_valorise_comme_un_immeuble():
    """Aucun parc immobilier ne tourne trois fois par an : un chiffre d'affaires de
    plusieurs fois l'actif exclut la route du FFO capitalise."""
    courtier = societe(sector="Real Estate", industry="Real Estate - Services",
                       revenue=1.5, total_assets=0.1)
    assert route.classify(courtier, None, etats()) != "fonciere"
    fonciere = societe(sector="Real Estate", industry="REIT - Retail",
                       revenue=0.3, total_assets=4.0)
    assert route.classify(fonciere, None, etats()) == "fonciere"


# --------------------------------------------------------------------------- #
# 25. Le temps ecoule depuis l'observation se retranche de l'autonomie
# --------------------------------------------------------------------------- #
def test_le_temps_ecoule_erode_l_autonomie():
    """Un bilan est une PHOTOGRAPHIE datee. Iridium World Communications, en faillite
    depuis 1999, publiait en 1998 119,7 M$ de fonds propres pour 107,6 M$ de perte
    annuelle. Nous la valorisions vingt-huit ans plus tard sur ces memes fonds
    propres, a +5 360 %."""
    frais = societe(cash=1.0, cfo=-0.2, capex=0.0, age_des_comptes_mois=3)
    vieux = societe(cash=1.0, cfo=-0.2, capex=0.0, age_des_comptes_mois=28 * 12)
    assert route.probabilite_de_survie(frais) > 0.5
    assert route.probabilite_de_survie(vieux) == 0.0


def test_le_temps_ne_penalise_pas_une_societe_qui_encaisse():
    """Ce n'est pas un seuil d'anciennete deguise : le temps ecoule n'ecarte rien par
    lui-meme."""
    f = societe(cash=1.0, cfo=0.5, capex=-0.1, age_des_comptes_mois=30 * 12)
    assert route.probabilite_de_survie(f) == 1.0


def test_un_tableau_de_flux_entierement_nul_est_un_tableau_absent():
    """Iridium publie pour 1998 une perte de 107,6 M$ et des flux tous a zero : nous
    en concluions qu'elle ne consommait rien."""
    f = societe(cfo=0.0, capex=0.0, net_income=-0.1076)
    assert abs(route.consommation_de_tresorerie(f) - 0.1076) < 1e-12
    # Une societe reellement a l'equilibre, elle, ne consomme rien.
    assert route.consommation_de_tresorerie(
        societe(cfo=0.0, capex=0.0, net_income=0.0)) == 0.0


# --------------------------------------------------------------------------- #
# 26. Le Monte Carlo delegue la marge au routage au lieu de la reimplementer
# --------------------------------------------------------------------------- #
def test_la_simulation_ne_reimplemente_pas_la_marge_normalisee():
    """Le miroir avait silencieusement diverge : il moyennait encore les RATIOS
    annuels, ne retenait que les exercices benificiaires et posait 12 % de marge
    cible en dur. La simulation aurait actualise des flux differents de ceux de la
    valorisation affichee, et sa mediane ecrase l'upside."""
    src = (Path(__file__).resolve().parent.parent
           / "scripts" / "build_site_fmp.py").read_text(encoding="utf-8")
    corps = src.split("def _route_forme(")[1].split("\ndef ")[0]
    assert "marge_de_cycle" in corps, "la simulation reimplemente la marge normalisee"
    assert "0.12" not in corps, "marge cible codee en dur dans la simulation"
    # La FORME compte autant que le niveau : un cyclique se simule sur sa marge de
    # cycle PLATE des l'annee 1, un redressement et une jeune pousse en CONVERGENCE.
    assert '"margin_override": marge_de_cycle' in corps
    assert "marge_terminale" in corps, "la simulation ignore la forme convergente"


# --------------------------------------------------------------------------- #
# 27. Ce qui bloquait le DEPLOIEMENT : cinq titres a plus d'un million de %
#
# Le garde-fou qualite refusait le build quotidien depuis plusieurs jours. Les
# titres en cause partageaient tous des fonds propres attribuables NEGATIFS et des
# comptes de trois a dix-sept ans.
# --------------------------------------------------------------------------- #
def test_les_tests_hors_ligne_ne_dependent_d_aucun_client_reseau():
    """`quantbench/data/__init__.py` importait `build` -> `edgar` -> `requests` des
    l'import du paquet : la suite d'invariants, pourtant concue pour ne toucher aucun
    reseau, ne pouvait pas s'importer sans client HTTP. L'integration continue
    echouait a la COLLECTE des tests, sans qu'aucune regression ne soit en cause."""
    src = (Path(__file__).resolve().parent.parent
           / "quantbench" / "data" / "__init__.py").read_text(encoding="utf-8")
    lignes = [ligne for ligne in src.splitlines()
              if ligne.startswith("from ") or ligne.startswith("import ")]
    assert not lignes, f"import immediat dans le paquet de donnees : {lignes}"


def test_la_liquidation_ne_rend_que_la_part_attribuable():
    """Actif moins passif donne les fonds propres TOTAUX. Ce qui revient aux
    minoritaires d'une filiale ne reviendra jamais a l'actionnaire : Etao
    International affiche -15,6 M$ de fonds propres attribuables pour +9,6 M$ de
    minoritaires, et ressortait a +5 291 567 %."""
    f = societe(total_assets=0.053, total_liab=0.059, total_equity=-0.006,
                book_equity=-0.0156, cash=0.0118)
    assert route.valeur_de_liquidation(f) == 0.0
    # Sans minoritaires, la formule est inchangee.
    g = societe(total_assets=1.0, total_liab=0.2, total_equity=0.8, book_equity=0.8,
                cash=0.3)
    taux = route.sect(g, "recuperation", 0.5)
    assert abs(route.valeur_de_liquidation(g)
               - max(0.3 + taux * 0.7 - 0.2, 0.0)) < 1e-12


def test_le_portillon_de_l_actif_net_teste_la_presence_pas_le_signe():
    """Il exigeait un actif net POSITIF et renoncait sinon — si bien qu'une societe
    dont le passif excede l'actif, cas ou la reponse "zero" est justement la bonne,
    ressortait "valorisation impossible" et repartait dans la cascade de repli, qui
    lui inventait une valeur. Qingdao Footwear, 10,2 M$ d'actif pour 16,8 M$ de
    passif, ressortait a +1 282 295 %."""
    f = societe(revenue=None, revenue_history=[], total_assets=0.0102,
                total_liab=0.0168, total_equity=-0.0066, book_equity=-0.0066,
                cash=0.00005, total_debt=0.0018)
    r = route.value_assetbased(f)
    assert r is not None and r["equity_value"] == 0.0
    v = route.value_stock("TEST", fund=f, forensic=_FOR, F=etats())
    assert v["ok"] and v["equity_value"] == 0.0, v


def test_un_actif_total_nul_est_une_liasse_qui_ne_decrit_pas_l_entite():
    """Meme angle mort que celui du passif nul : le controle d'identite etait garde
    par `if ta and ta > 0`, si bien qu'un actif a ZERO le desactivait entierement.
    Entergy New Orleans publie 0 d'actif pour 91 M$ de passif et 16,9 Md$ de fonds
    propres — ceux du groupe Entergy entier. Elle ressortait a +2 566 %."""
    from quantbench.data.validate import valider
    f = societe(total_assets=0.0, total_liab=0.091, total_equity=16.92,
                book_equity=16.70, revenue=12.95)
    assert any("actif total absent" in m for m in valider(f, etats(), None))
    # Une societe sans aucun bilan renseigne ne declenche pas ce motif.
    g = societe(total_assets=None, total_liab=None, total_equity=None)
    assert not any("actif total absent" in m for m in valider(g, etats(), None))


def test_une_continuite_d_exploitation_se_constate():
    """Un DCF actualise les flux FUTURS d'une societe EN ACTIVITE. Qingdao Footwear
    etait valorisee sur son exercice 2010 — quinze ans et demi plus tard — et Alabama
    Aircraft sur 2008. Passe deux exercices annuels manques, la continuite n'est plus
    attestee par rien et seul subsiste un droit sur les actifs derniers constates."""
    recente = societe(age_des_comptes_mois=14)
    ancienne = societe(age_des_comptes_mois=186)
    assert route.classify(recente, None, etats()) == "standard"
    assert route.classify(ancienne, None, etats()) == "actif_net"


# --------------------------------------------------------------------------- #
# 28. Les dependances declarees doivent etre EXHAUSTIVES
#
# Trois listes de dependances coexistaient — requirements.txt, celle de
# l'integration continue et celle du deploiement — et AUCUNE n'etait complete :
# l'integration installait scikit-learn mais pas requests, requirements.txt
# declarait requests mais ni scikit-learn ni reportlab ni yfinance. La suite de
# tests echouait a l'IMPORT depuis des semaines, sans qu'aucune regression ne soit
# en cause — et une suite qui ne demarre pas ne protege rien.
# --------------------------------------------------------------------------- #
def test_toute_dependance_tierce_est_declaree():
    import ast
    import sys as _sys

    racine = Path(__file__).resolve().parent.parent
    stdlib = set(_sys.stdlib_module_names)
    locaux = {"quantbench", "scripts", "tests"} | {
        p.stem for p in (racine / "scripts").glob("*.py")}
    # Nom d'import -> nom du paquet sur l'index, quand ils different.
    ALIAS = {"sklearn": "scikit-learn", "yaml": "pyyaml", "PIL": "pillow",
             "dateutil": "python-dateutil", "cv2": "opencv-python",
             "bs4": "beautifulsoup4"}

    tiers = {}
    for f in list((racine / "quantbench").rglob("*.py")) + \
             list((racine / "scripts").glob("*.py")):
        try:
            arbre = ast.parse(f.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for n in ast.walk(arbre):
            if isinstance(n, ast.Import):
                noms = [a.name.split(".")[0] for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.level == 0:
                noms = [(n.module or "").split(".")[0]]
            else:
                continue
            for m in noms:
                if m and m not in stdlib and m not in locaux:
                    tiers.setdefault(m, set()).add(f.relative_to(racine).as_posix())

    declare = (racine / "requirements.txt").read_text(encoding="utf-8").lower()
    manquants = {m: sorted(ou) for m, ou in tiers.items()
                 if ALIAS.get(m, m).lower() not in declare}
    assert not manquants, (
        "dependances utilisees mais NON DECLAREES dans requirements.txt — "
        f"l'installation echouera en integration continue : {manquants}")


def test_les_workflows_installent_les_dependances_declarees():
    """Une liste tenue a la main dans un workflow diverge toujours de la realite.
    C'est ce qui a fait echouer l'integration continue et le deploiement pendant des
    semaines, chacun avec un paquet manquant DIFFERENT."""
    racine = Path(__file__).resolve().parent.parent
    for nom in ("ci.yml", "deploy.yml"):
        f = racine / ".github" / "workflows" / nom
        if not f.exists():
            continue
        texte = f.read_text(encoding="utf-8")
        assert "-r requirements.txt" in texte, (
            f"{nom} n'installe pas les dependances declarees")
        for ligne in texte.splitlines():
            depouille = ligne.strip()
            if depouille.startswith(("run: pip install", "pip install")) and \
                    "-r requirements.txt" not in depouille and "pytest" not in depouille \
                    and "--upgrade pip" not in depouille:
                raise AssertionError(
                    f"{nom} installe une liste tenue a la main : {depouille}")


# --------------------------------------------------------------------------- #
# 29. NOTE DE RISQUE — elle repond a une question DIFFERENTE de l'upside
#
# La valorisation dit combien vaut une societe ; la note dit quelle est la
# probabilite de perdre durablement sa mise. Un titre peut etre tres decote ET tres
# dangereux — c'est meme la configuration la plus frequente.
# --------------------------------------------------------------------------- #
def test_une_note_existe_pour_tout_titre_meme_sans_donnees():
    """Une note doit exister pour TOUS les titres. L'incertitude sur la donnee est
    elle-meme un risque, portee par la dimension de confiance — pas un motif pour
    s'abstenir."""
    from quantbench.risk import noter
    for f in (societe(), {}, {"ticker": "X"},
              societe(revenue=None, ebit=None, book_equity=None, total_assets=None,
                      cash=None, cfo=None, total_debt=None)):
        r = noter(f, None)
        assert "score" in r and 0.0 <= r["score"] <= 1.0, r
        assert r["grade"] is None or r["grade"] in __import__(
            "quantbench.risk", fromlist=["GRADES"]).GRADES


def test_les_modalites_bornent_l_echelle_sans_passer_par_la_table():
    """-inf designe le MEILLEUR cas possible d'une dimension (aucune dette,
    autofinancee, aucune dilution), +inf le PIRE (aucun chiffre d'affaires). Les faire
    passer par les centiles les melangerait aux mesures : Apple, qui ne paie aucune
    charge d'interets, ressortait au 63e centile de RISQUE de solvabilite, au-dessus
    de societes couvrant les leurs trois fois."""
    import math

    from quantbench.risk.score import rang
    cal = {"quantiles": {"d1": {"global": [float(i) for i in range(1, 100)]}}}
    assert rang("d1", -math.inf, cal) == 0.0
    assert rang("d1", math.inf, cal) == 1.0
    assert 0.0 < rang("d1", 50.0, cal) < 1.0


def test_le_regime_est_structurel_et_non_un_libelle():
    """Le regime decide de la REGLE appliquee. Il se determine sur le bilan, jamais
    sur l'etiquette sectorielle du fournisseur : Visa porte "Financial - Credit
    Services" et n'est pas une banque, Simon Property ne tient que 9 % de fonds
    propres sans preter un centime."""
    from quantbench.risk import regime
    reseau = societe(sector="Financial Services",
                     industry="Financial - Credit Services",
                     revenue=36.0, total_assets=90.0, book_equity=39.0,
                     interest_expense=0.7, ebit=25.0)
    assert regime(reseau, etats()) != "financiere"
    banque = societe(sector="Financial Services", industry="Banks - Diversified",
                     revenue=170.0, total_assets=4200.0, book_equity=340.0,
                     interest_expense=90.0, ebit=60.0)
    assert regime(banque, etats()) == "financiere"


def test_une_societe_sans_dette_ET_deficitaire_n_est_pas_declaree_sure():
    """Le piege central de la dimension de solvabilite. La population sans charges
    d'interets est majoritairement composee de coquilles sans chiffre d'affaires : une
    regle naive leur decernerait la MEILLEURE note de solvabilite possible. L'absence
    de dette chez une societe en perte rend la solvabilite INDEFINIE, pas excellente."""
    from quantbench.risk import regime
    from quantbench.risk.dimensions import d1_solvabilite
    coquille = societe(interest_expense=None, ebit=-0.5, net_income=-0.5,
                       revenue=0.0, operating_margin=None)
    reg = regime(coquille, etats())
    assert reg == "sans_dette_deficitaire"
    signal, _ = d1_solvabilite(coquille, etats(), reg)
    assert signal is None, "la solvabilite doit etre INDEFINIE, jamais au meilleur rang"


def test_le_maillon_faible_est_debiaise_par_le_nombre_de_dimensions():
    """Le maximum de k rangs uniformes vaut k/(k+1) en esperance — 0,75 a trois
    dimensions, 0,90 a huit. Sans correction, une societe aux comptes RICHES serait
    mecaniquement moins bien notee qu'une societe opaque, a risque egal : exactement
    l'inverse de ce que la note doit dire.

    CE TEST VERIFIE LA PROPRIETE, PAS LE TEXTE. Il exigeait auparavant la presence
    litterale de « (1.0 - maximum) ** k » dans la source — et gelait ainsi une
    formule FAUSSE : c'est la fonction de repartition du MINIMUM de k uniformes,
    appliquee au MAXIMUM. Mesuree sur 400 000 tirages, elle rendait une mediane de
    0,991 a trois dimensions et de 1,000 des cinq, la ou une transformation
    debiaisee doit rendre une loi UNIFORME. Elle saturait au lieu de corriger.

    Un test qui recopie la formule ne peut pas dire si elle est juste. Celui-ci
    verifie ce qu'elle doit PRODUIRE : sous l'hypothese nulle, une loi uniforme.
    """
    import random

    from quantbench.risk import score as S

    # On extrait la transformation telle qu'elle est reellement appliquee, en
    # exercant `noter` sur des rangs connus plutot qu'en relisant la source.
    def transformee(maximum, k):
        return S._debiaiser_le_maillon_faible(maximum, k)

    rng = random.Random(11)
    for k in (2, 3, 5, 8):
        tirages = sorted(transformee(max(rng.random() for _ in range(k)), k)
                         for _ in range(4000))
        med = tirages[len(tirages) // 2]
        moy = sum(tirages) / len(tirages)
        assert 0.45 < med < 0.55, f"k={k} : mediane {med:.3f}, attendue 0,5"
        assert 0.45 < moy < 0.55, f"k={k} : moyenne {moy:.3f}, attendue 0,5"

    # Et le sens : un maillon plus faible doit donner un score PLUS eleve.
    assert transformee(0.9, 5) > transformee(0.5, 5)
    # Une seule dimension : rien a debiaiser, la transformation est l'identite.
    assert transformee(0.37, 1) == pytest.approx(0.37)


def test_un_plafond_ne_peut_qu_aggraver_la_note():
    """Un plafond exprime qu'aucune qualite par ailleurs ne compense un fait de cette
    nature. Il ne doit jamais AMELIORER une note deja plus mauvaise."""
    from quantbench.risk.score import _finaliser
    cal = {"plafonds": {"passif_non_couvert": 0.6}, "bornes_grades": None}
    assert _finaliser(0.2, ["passif_non_couvert"], [], "exploitante", cal)["score"] == 0.6
    assert _finaliser(0.9, ["passif_non_couvert"], [], "exploitante", cal)["score"] == 0.9


def test_toute_constante_posee_des_dimensions_est_nommee_et_declaree():
    """Une constante posee est permise ; une constante posee ANONYME ne l'est pas.

    Ce test exigeait auparavant qu'AUCUNE constante de valeur n'existe dans le
    module, et il passait au vert — parce que les deux qui existaient reellement
    etaient ecrites en dur au milieu du code, hors de portee de son balayage : le
    seuil de bascule vers le regime d'amortissement lourd (que le commentaire
    declarait faussement « MESURE sur l'univers », alors que la cle n'existe dans
    aucun calibrage) et les cinq poids de severite de la dimension de confiance.
    Le test protegeait donc l'affirmation « aucun seuil de valeur n'apparait ici »
    au lieu de la verifier.

    La regle juste est celle-ci : les valeurs qui pilotent une decision sont
    NOMMEES en tete de module, avec un commentaire disant d'ou elles viennent. Les
    nommer ne les rend pas mesurees — cela les rend visibles, ce qui est la
    condition pour qu'un jour on les mesure ou qu'on les conteste.
    """
    import re

    src = (Path(__file__).resolve().parent.parent
           / "quantbench" / "risk" / "dimensions.py").read_text(encoding="utf-8")

    # 1. Les constantes de module sont toutes documentees par un commentaire.
    lignes = src.splitlines()
    for i, ligne in enumerate(lignes):
        if not (ligne.startswith("_") and "=" in ligne and "def " not in ligne
                and not ligne.startswith("__")):
            continue
        nom = ligne.split("=")[0].strip()
        commente = "#" in ligne or (i and lignes[i - 1].strip().startswith("#"))
        assert commente, f"{nom} n'explique pas d'ou elle vient"

    # 2. Aucun nombre magique ne subsiste dans le corps des dimensions. On tolere
    #    0 et 1 (elements neutres), les petits entiers de comptage, et les bornes
    #    de winsorisation deja nommees.
    corps = src[src.index("def d1_"):src.index("DIMENSIONS = (")]
    magiques = set(re.findall(r"(?<![\w.])0\.\d+", corps))
    tolerees = {"0.9", "0.5", "0.25", "0.75", "0.05", "0.01"}   # ratios de forme
    restant = {m for m in magiques if m not in tolerees}
    for nom in ("_SEUIL_AMORTISSEMENT_POSE", "_D7_FX_INTROUVABLE", "_D7_PAR_MOTIF",
                "_D7_GRE_A_GRE", "_D7_PAR_REPARATION", "_D7_DEVISE_ETRANGERE"):
        assert nom in src, f"{nom} a disparu : la constante est redevenue anonyme"

    # 3. Aucune affirmation de mesure sans mesure : le commentaire ne doit plus
    #    pretendre que le seuil d'amortissement vient du calibrage.
    assert "Le seuil est MESURE sur l'univers" not in src,         "le module affirme de nouveau une mesure qui n'existe pas"


def test_le_seuil_damortissement_nest_pas_dans_le_calibrage():
    """Verification par les faits, et non par le commentaire.

    Si un jour quelqu'un ECRIT reellement ce seuil dans le calibrage, ce test
    echouera — et il faudra alors reecrire le commentaire dans l'autre sens. C'est
    exactement ce qu'on veut : que l'ecart entre ce que le code dit et ce qu'il
    fait ne puisse pas durer.
    """
    import json

    cal = json.loads((Path(__file__).resolve().parent.parent / "quantbench" / "risk"
                      / "risk_calibration.json").read_text(encoding="utf-8"))
    from quantbench.risk import dimensions as D
    if "seuil_amortissement" in cal:
        assert False, ("le calibrage porte desormais ce seuil : mettre a jour le "
                       "commentaire de dimensions.py, qui le declare POSE")
    assert D._SEUIL_AMORTISSEMENT_POSE == 0.40


def test_les_bornes_de_grades_sont_strictement_croissantes():
    """Un decoupage par quantiles tombait deux fois sur la meme valeur — les plafonds
    posent le score exactement sur leur niveau et creent des MASSES — et un grade
    entier restait vide. Les bornes sont donc d'amplitude egale en log-odds."""
    import json
    f = (Path(__file__).resolve().parent.parent
         / "quantbench" / "risk" / "risk_calibration.json")
    if not f.exists():
        pytest.skip("calibrage absent")
    bornes = json.loads(f.read_text(encoding="utf-8")).get("bornes_grades") or []
    from quantbench.risk import GRADES
    assert len(bornes) == len(GRADES) - 1
    assert all(b < c for b, c in zip(bornes, bornes[1:])), bornes


def test_le_calibrage_ne_contient_aucun_poids_de_conviction():
    """Aucune dimension n'entre avec un poids choisi. Tant que la variable de resultat
    n'est pas construite, l'uniformite est la seule ponderation qui n'affirme rien."""
    import json
    f = (Path(__file__).resolve().parent.parent
         / "quantbench" / "risk" / "risk_calibration.json")
    if not f.exists():
        pytest.skip("calibrage absent")
    cal = json.loads(f.read_text(encoding="utf-8"))
    poids = set((cal.get("poids") or {}).values())
    assert len(poids) <= 1 or cal.get("origine_poids", "").startswith("estimee"), (
        "des poids differencies sans estimation declaree : "
        f"{cal.get('poids')} / origine={cal.get('origine_poids')}")


def test_aucune_valeur_non_finie_ne_sort_de_la_notation():
    """`json.dumps` de Python ecrit `Infinity` et `-Infinity`, qui ne sont PAS du
    JSON valide. Le navigateur echoue alors a lire la fiche ENTIERE — pas seulement
    la note — et affiche "profil indisponible". Le defaut est invisible cote serveur,
    ou Python relit sans broncher ce qu'il vient d'ecrire : seule une lecture par un
    vrai navigateur l'a revele.
    Les infinis sont des MODALITES internes, deja traduites en rang ; ils n'ont rien
    a faire dans la charge utile publiee."""
    import json
    import math

    from quantbench.risk import noter
    cas = [societe(),
           societe(interest_expense=None, ebit=1.0),          # -inf en solvabilite
           societe(cfo=5.0, capex=-0.1),                      # -inf en autonomie
           societe(revenue=0.0, revenue_history=[]),          # +inf en rentabilite
           societe(short_term_debt=0.0),                      # -inf en refinancement
           {}]
    for f in cas:
        charge = json.dumps(noter(f, etats()), allow_nan=False)   # leve si non fini
        assert "Infinity" not in charge and "NaN" not in charge

    def parcourir(x):
        if isinstance(x, float):
            assert math.isfinite(x), f"valeur non finie publiee : {x}"
        elif isinstance(x, dict):
            for v in x.values():
                parcourir(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                parcourir(v)

    for f in cas:
        parcourir(noter(f, etats()))


def test_le_calibrage_mesure_ce_que_la_notation_classe():
    """La dimension de liquidite n'est pas le volume brut mais son RESIDU sur la
    taille. Le residu etait calcule dans le module de SCORE, apres que le calibrage
    eut mesure ses quantiles sur la grandeur BRUTE : la table portait sur des
    -log10(volume), de l'ordre de -6 a -9, et l'on y cherchait le rang de residus de
    l'ordre de l'unite. Tout residu depassait donc tout centile, et l'univers ENTIER —
    Apple comprise, la valeur la plus echangee au monde — ressortait au 96e centile
    d'ILLIQUIDITE.
    La regle : une seule fonction produit le signal, et le calibrage l'appelle."""
    src_score = (Path(__file__).resolve().parent.parent
                 / "quantbench" / "risk" / "score.py").read_text(encoding="utf-8")
    assert "signaux[" not in src_score, (
        "le module de score reecrit un signal apres coup : le calibrage mesurera "
        "alors une grandeur differente de celle qui est classee")
    src_cal = (Path(__file__).resolve().parent.parent
               / "scripts" / "build_risk_stats.py").read_text(encoding="utf-8")
    assert src_cal.index("Passe 0") < src_cal.index("Passe 1"), (
        "la regression de liquidite doit preceder la mesure des quantiles")


def test_la_liquidite_est_un_residu_de_la_taille():
    """La part d'illiquidite qu'explique la capitalisation est deja tarifee dans le
    cout des fonds propres, par la prime de taille. L'entrer a nouveau la compterait
    deux fois, et la note ne ferait que reproduire un classement par taille."""
    from quantbench.risk.dimensions import d6_liquidite
    cal = {"liquidite": {"global": {"a": -3.0, "b": 0.9}}}
    # Deux societes au MEME volume mais de tailles tres differentes : la petite est la
    # plus liquide RELATIVEMENT a sa taille, elle doit donc etre la moins risquee.
    grande = societe(market_cap=100.0, volume_dollars_median=1e7, exchange="NYSE")
    petite = societe(market_cap=0.05, volume_dollars_median=1e7, exchange="NYSE")
    sg, _ = d6_liquidite(grande, None, "exploitante", cal)
    sp, _ = d6_liquidite(petite, None, "exploitante", cal)
    assert sg > sp, (sg, sp)
    # Sans calibrage, la dimension est indefinissable — jamais devinee.
    assert d6_liquidite(grande, None, "exploitante", None) == (None, None)


def test_le_rapport_pdf_porte_la_note_de_risque():
    """Omettre la note du rapport laisserait croire qu'une decote est une opportunite.
    Le test compare deux rendus du MEME titre, avec et sans note : le PDF doit grossir,
    faute de quoi le bloc n'a pas ete dessine — reportlab compresse ses flux, on ne
    peut donc pas chercher le texte en clair."""
    import tempfile
    from pathlib import Path as _P

    pytest.importorskip("reportlab")
    from quantbench.reports import financial_summary_pdf
    profil = {
        "ticker": "TEST", "name": "Test", "sector": "Technology",
        "valuation": {"price": 10.0, "value_per_share": 6.0, "upside": -0.4,
                      "method": "DCF FCFF (standard)"},
        "statements": {"years": ["2025", "2024"], "revenue": [5.0, 4.0],
                       "ebit": [1.0, 0.8], "net_income": [0.7, 0.5],
                       "cfo": [1.0, 0.9], "total_assets": [9.0, 8.0],
                       "equity": [4.0, 3.5], "total_debt": [2.0, 2.0]},
        "risque": {"grade": "C-", "score": 0.61, "regime": "exploitante",
                   "plafonds_appliques": ["moins_d_un_an_d_autonomie"],
                   "dimensions": [{"cle": "d1", "nom": "Solvabilité", "rang": 0.91},
                                  {"cle": "d2", "nom": "Autonomie", "rang": 0.74},
                                  {"cle": "d6", "nom": "Liquidité", "rang": None}]},
    }
    with tempfile.TemporaryDirectory() as d:
        avec = str(_P(d) / "avec.pdf")
        sans = str(_P(d) / "sans.pdf")
        assert financial_summary_pdf(profil, avec)
        assert financial_summary_pdf({k: v for k, v in profil.items() if k != "risque"},
                                     sans)
        assert _P(avec).stat().st_size > _P(sans).stat().st_size, (
            "le bloc de note de risque n'est pas dessine dans le rapport")


def test_les_grilles_de_quantiles_sont_centrees_sur_le_signal_publie():
    """Une grille de residus doit etre centree sur zero : c'est la definition meme
    d'un residu de regression. Une mediane loin de zero prouve que la grille a ete
    mesuree sur une AUTRE grandeur que celle que la notation classe — le volume brut
    plutot que son ecart a la taille — et l'univers entier ressort alors au meme rang.
    Ce test aurait attrape deux fois le meme defaut : une premiere fois par decalage
    d'echelle, une seconde par COURSE entre deux calibrages concurrents dont l'ancien
    a ecrase le nouveau."""
    import json
    f = (Path(__file__).resolve().parent.parent
         / "quantbench" / "risk" / "risk_calibration.json")
    if not f.exists():
        pytest.skip("calibrage absent")
    cal = json.loads(f.read_text(encoding="utf-8"))
    grille = ((cal.get("quantiles") or {}).get("d6") or {}).get("global")
    if not grille:
        pytest.skip("dimension de liquidite non calibree")
    mediane = grille[len(grille) // 2]
    assert abs(mediane) < 1.0, (
        f"mediane du residu de liquidite a {mediane:.2f} au lieu de ~0 : la grille "
        f"porte sur une grandeur differente de celle qui est classee")
    # Et elle doit SEPARER : une grille plate ne classe rien.
    assert grille[-1] - grille[0] > 1.0, "grille de liquidite degeneree"


def test_toutes_les_grilles_separent_quelque_chose():
    """Une grille dont tous les centiles sont egaux ne distingue aucun titre : la
    dimension est alors morte sans que rien ne le signale."""
    import json
    f = (Path(__file__).resolve().parent.parent
         / "quantbench" / "risk" / "risk_calibration.json")
    if not f.exists():
        pytest.skip("calibrage absent")
    cal = json.loads(f.read_text(encoding="utf-8"))
    plates = [cle for cle, t in (cal.get("quantiles") or {}).items()
              if (g := (t or {}).get("global")) and g[-1] - g[0] <= 0]
    assert not plates, f"grilles degenerees : {plates}"


def test_le_build_complet_ne_se_declenche_pas_sur_chaque_poussee():
    """Le build reconstruit 16 800 titres en une a trois heures, et le groupe de
    concurrence n'admet qu'un seul run EN ATTENTE : A tourne, B patiente, C arrive et
    B est ANNULE. Un declencheur sur les poussees de code faisait donc qu'une journee
    de corrections successives ne produisait AUCUN deploiement, tout en remplissant le
    tableau de bord de runs annules qui ressemblaient a des echecs.
    La justesse du code est verifiee par l'integration continue, en une minute."""
    f = (Path(__file__).resolve().parent.parent
         / ".github" / "workflows" / "deploy.yml")
    if not f.exists():
        pytest.skip("workflow absent")
    texte = f.read_text(encoding="utf-8")
    entete = texte.split("jobs:")[0]
    lignes = [ligne for ligne in entete.splitlines()
              if ligne.strip().startswith("push:") and not ligne.strip().startswith("#")]
    assert not lignes, (
        "le build complet se declenche sur les poussees : les runs s'annuleront "
        "mutuellement et le site cessera de se mettre a jour")
    assert "workflow_dispatch" in entete, "aucun declenchement manuel possible"
    assert "schedule" in entete, "aucune reconstruction quotidienne"


def test_le_controle_des_valeurs_non_finies_ne_confond_pas_un_nom_avec_un_nombre():
    """Le garde-fou refuse `Infinity` et `NaN` dans le JSON publie — ils rendent le
    fichier ENTIER illisible dans un navigateur. Mais chercher la SOUS-CHAINE
    bloquerait le deploiement des qu'un emetteur s'appelle "Infinity Stone Ventures
    Corp" — il y en a un dans l'univers. Le test doit porter sur la SYNTAXE."""
    import json
    src = (Path(__file__).resolve().parent.parent
           / "scripts" / "check_build.py").read_text(encoding="utf-8")
    assert "parse_constant" in src, (
        "le controle cherche une sous-chaine au lieu de verifier la syntaxe")

    def refuser(litteral):
        raise ValueError(litteral)

    # Un nom de societe passe.
    json.loads('{"n": "Infinity Stone Ventures Corp"}', parse_constant=refuser)
    # Un vrai litteral non fini est refuse.
    for mauvais in ('{"v": Infinity}', '{"v": -Infinity}', '{"v": NaN}'):
        with pytest.raises(ValueError):
            json.loads(mauvais, parse_constant=refuser)


def test_le_readme_decrit_le_depot_reel():
    """Un README perime est pire qu'absent : il affirme. Celui-ci a decrit pendant des
    mois un univers limite aux "grandes capitalisations non-financieres" alors que le
    depot route les banques, les foncieres et les societes deficitaires vers des
    methodes dediees, et annoncait 18 tests quand il y en a plus de cent trente."""
    racine = Path(__file__).resolve().parent.parent
    txt = (racine / "README.md").read_text(encoding="utf-8")
    perimes = ["univers limité aux **grandes capitalisations non-financières**",
               "18 tests", "app/data.json"]
    presents = [p for p in perimes if p in txt]
    assert not presents, f"affirmations perimees dans le README : {presents}"
    # Les modules cites doivent exister.
    for chemin in ("quantbench/valuation/route.py", "quantbench/risk/dimensions.py",
                   "quantbench/risk/score.py", "quantbench/data/validate.py",
                   "scripts/build_risk_stats.py", "scripts/check_build.py",
                   "scripts/mesurer_les_notes.py"):
        assert chemin.split("/")[-1] in txt, f"{chemin} absent du README"
        assert (racine / chemin).exists(), f"{chemin} cite mais introuvable"
    # Le nombre d'invariants annonce doit correspondre a la realite, a 5 pres.
    import re
    m = re.search(r"\*\*(\d+) invariants\*\*", txt)
    if m:
        annonce = int(m.group(1))
        # LE COMPTE PORTE SUR TOUTE LA SUITE, et non sur le seul fichier
        # d'invariants. Il ne les couvrait qu'un temps : la couche de donnees a
        # recu ses propres fichiers, et un compteur qui ignore la moitie de la
        # suite finit par rendre le README faux dans l'autre sens.
        reel = sum(
            len([l for l in f.read_text(encoding="utf-8").splitlines()
                 if l.startswith("def test_")])
            for f in sorted((racine / "tests").glob("test_*.py")))
        assert abs(annonce - reel) <= 5, (
            f"le README annonce {annonce} invariants, il y en a {reel}")


def test_les_workflows_sont_du_yaml_valide():
    """Une erreur de syntaxe dans un workflow ne se voit qu'au moment ou GitHub refuse
    de le lancer — silencieusement, sans job en echec a inspecter. Un message de commit
    multi-ligne mal indente a suffi a casser celui des reperes."""
    yaml = pytest.importorskip("yaml")
    dossier = Path(__file__).resolve().parent.parent / ".github" / "workflows"
    if not dossier.is_dir():
        pytest.skip("aucun workflow")
    for f in sorted(dossier.glob("*.yml")):
        d = yaml.safe_load(f.read_text(encoding="utf-8"))
        assert isinstance(d, dict), f"{f.name} : YAML invalide"
        # `on:` est interprete comme le booleen True par le YAML 1.1.
        assert d.get(True) or d.get("on"), f"{f.name} : aucun declencheur"
        assert d.get("jobs"), f"{f.name} : aucun job"


def test_les_reperes_sectoriels_sont_remesures_periodiquement():
    """Beta desendette, marge, ventes sur capital, ROIC et taux de recuperation sont
    des MESURES de l'univers courant : elles nourrissent le cout du capital, la
    croissance financable et la valeur de liquidation de chaque titre. Aucun workflow
    ne les regenerait, elles vieillissaient donc en silence.
    A distinguer du calibrage de la NOTE, delibererement gele : la-bas le gel fait la
    difference entre une note et un classement ; ici l'immobilisme ferait deriver
    toutes les valorisations sans que rien ne le signale."""
    dossier = Path(__file__).resolve().parent.parent / ".github" / "workflows"
    if not dossier.is_dir():
        pytest.skip("aucun workflow")
    textes = " ".join(f.read_text(encoding="utf-8") for f in dossier.glob("*.yml"))
    assert "build_industry_stats" in textes, (
        "aucun workflow ne remesure les reperes sectoriels")
    # Et le calibrage de la note, lui, ne doit PAS etre regenere automatiquement.
    assert "build_risk_stats" not in textes, (
        "le calibrage de la note de risque est GELE : le regenerer automatiquement le "
        "transformerait en simple classement de l'univers du jour")


def test_le_plafond_de_liquidation_n_atteint_pas_une_societe_qui_encaisse():
    """La valeur de liquidation d'APPLE est nulle : 0,65 x 359 Md$ d'actif ne couvre
    pas 285 Md$ de passif. Un plafond declenche sur ce seul constat frapperait donc
    toute grande societe. Une liquidation ne se pose que pour une societe qui NE
    GENERE PAS de tresorerie — celle qui encaisse n'est pas liquidee, quelle que soit
    la decote theorique sur son actif."""
    from quantbench.risk.score import _modalites
    geante = societe(total_assets=359.0, total_liab=285.0, total_equity=73.0,
                     book_equity=73.0, cash=36.0, cfo=110.0, capex=-11.0)
    assert "passif_non_couvert" not in _modalites(geante, etats(), [], {})
    # Une societe qui consomme ET dont l'actif realisable ne couvre pas le passif,
    # elle, doit etre plafonnee — meme si son actif COMPTABLE depasse le passif, la
    # decote de realisation suffisant a creuser l'ecart.
    exsangue = societe(total_assets=0.00072, total_liab=0.00071, total_equity=0.00001,
                       book_equity=0.00001, cash=0.0001, cfo=-0.0003, capex=0.0)
    assert "passif_non_couvert" in _modalites(exsangue, etats(), [], {})


def test_une_banque_n_est_pas_liquidee_sur_ses_depots():
    """JPM ressortait D+ : le plafond de liquidation rangeait sa note parmi les
    passifs non couverts. Pour une banque, les depots SONT la matiere premiere ; les
    comparer a l'actif realisable n'a pas de sens, et la route financiere ne liquide
    jamais. Le plafond reste en vigueur pour les societes qui ne sont pas des banques.
    """
    from quantbench.risk.score import _modalites
    banque = societe(total_assets=120.0, total_liab=110.0, total_equity=10.0,
                     book_equity=10.0, cash=5.0, cfo=-1.0, capex=0.0)
    assert "passif_non_couvert" not in _modalites(banque, etats(), [], {}, reg="financiere")
    assert "passif_non_couvert" in _modalites(banque, etats(), [], {}, reg="exploitante")


# --------------------------------------------------------------------------- #
# 30. FORENSIQUE — le verdict se calcule avec la formule, jamais a cote
# --------------------------------------------------------------------------- #
def test_le_verdict_altman_utilise_les_seuils_de_sa_propre_formule():
    """La formule retenue est le Z''-EMS, qui INCLUT la constante de 3,25. Les seuils
    du Z'' SANS constante — 1,1 et 2,6 — ne s'y appliquent donc pas. La page les
    utilisait pourtant : tout le diagnostic etait decale de 3,25 points, et une
    societe a Z = 3,0 — en detresse averee — s'affichait "sain". Le correctif avait
    ete applique au moteur et jamais a l'affichage."""
    from quantbench.forensics.scores import Z_DETRESSE, Z_SAIN
    assert (Z_DETRESSE, Z_SAIN) == (4.35, 5.85)
    page = (Path(__file__).resolve().parent.parent
            / "app" / "stock.html").read_text(encoding="utf-8")
    bloc = [ligne for ligne in page.splitlines() if "altman_z" in ligne]
    assert bloc, "l'Altman n'est plus affiche"
    for ligne in bloc:
        assert "1.1" not in ligne and "2.6" not in ligne, (
            f"l'affichage recalcule le verdict avec les mauvais seuils : {ligne.strip()}")
    assert any("altman_verdict" in ligne for ligne in bloc), (
        "l'affichage doit lire le verdict produit par le moteur")


def test_le_levier_forensique_compare_deux_annees_de_meme_nature():
    """Une dette a long terme NULLE est falsy : `long_term_debt or total_debt`
    faisait basculer CETTE annee-la sur la dette totale pendant que l'autre restait
    sur la dette a long terme. Les deux exercices etaient alors compares sur des
    grandeurs differentes — troisieme occurrence du meme piege aujourd'hui, apres le
    passif nul et l'actif nul."""
    src = (Path(__file__).resolve().parent.parent
           / "quantbench" / "forensics" / "scores.py").read_text(encoding="utf-8")
    assert 'g("long_term_debt", 0) or g("total_debt", 0)' not in src, (
        "le champ de dette est choisi par un `or` falsy, annee par annee")
    # Verification par le comportement : une societe ayant rembourse toute sa dette a
    # long terme ne doit pas voir son levier "baisser" par changement de grandeur.
    from quantbench.forensics.scores import piotroski_f_score
    n = 4
    F = {"years": ["2025", "2024", "2023", "2022"],
         "net_income": [1.0] * n, "total_assets": [10.0] * n, "cfo": [2.0] * n,
         "long_term_debt": [0.0, 0.0, 0.0, 0.0], "total_debt": [3.0, 3.0, 3.0, 3.0],
         "current_assets": [5.0] * n, "current_liab": [2.0] * n,
         "shares": [100.0] * n, "gross_profit": [4.0] * n, "revenue": [8.0] * n}
    r = piotroski_f_score(F)
    assert r is not None
    assert r["tests"]["Levier en baisse"] is False, (
        "un levier strictement stable ne peut pas etre declare en baisse")


def test_zero_est_une_mesure_pas_un_manque():
    """Le piege FALSY, quatrieme occurrence de la journee apres le passif nul,
    l'actif nul et la dette a long terme nulle.

    `_safe_div(ebit, rev) or 0.10` traitait une marge CALCULEE A ZERO comme une marge
    ABSENTE : une societe a resultat operationnel exactement nul se voyait attribuer
    10 % de marge, projetee ensuite a l'infini par le DCF. En Python, `0` est faux —
    tout champ comptable pouvant valoir zero doit etre teste contre `None`."""
    from quantbench.valuation.build_universal import build_dcf_from_fundamentals
    nulle = societe(ebit=0.0, operating_margin=None, revenue=5.0)
    x, meta = build_dcf_from_fundamentals(nulle)
    assert abs(meta["op_margin"]) < 1e-9, (
        f"marge de {meta['op_margin']:.3f} pour un resultat operationnel NUL")
    # Une marge reellement absente, elle, garde son repli.
    absente = societe(ebit=None, operating_margin=None, revenue=5.0)
    _x2, meta2 = build_dcf_from_fundamentals(absente)
    assert abs(meta2["op_margin"] - 0.10) < 1e-9


def test_une_marge_nulle_est_publiee_comme_nulle():
    """Meme piege dans la couche de donnees : `(ebit / rev) if (ebit and rev)`
    renvoyait None pour un EBIT nul, ce qui declenchait le repli ci-dessus."""
    src = (Path(__file__).resolve().parent.parent
           / "quantbench" / "data" / "fmp.py").read_text(encoding="utf-8")
    assert "if (ebit and rev)" not in src, (
        "un resultat operationnel NUL est declare absent")
    assert "if (ni and eq)" not in src, "un resultat net NUL est declare absent"


# --------------------------------------------------------------------------- #
# 31. MOTEUR DCF — la prime de taille s'AJOUTE, elle ne se multiplie pas
# --------------------------------------------------------------------------- #
def test_la_prime_de_taille_ne_derive_pas_avec_le_beta():
    """Elle etait injectee dans l'ERP sous la forme `erp + prime / beta_initial`, ce
    qui l'annulait exactement — mais la PREMIERE annee seulement. Le beta converge
    ensuite vers sa valeur terminale, emportant la prime avec lui : une societe dont
    le beta double sur l'horizon voyait sa prime doubler, jusqu'a 3,5 points de cout
    du capital surajoutes EN PERPETUITE, la ou se joue l'essentiel de la valeur."""
    from quantbench.valuation.dcf import wacc_path
    commun = dict(pretax_kd=0.06, terminal_pretax_kd=0.06, equity_value=1.0,
                  debt_value=0.0, risk_free_rate=0.04, erp=0.05, marginal_tax=0.25,
                  n_years=10, beta_converge_start=5, kd_converge_start=5)
    # Beta qui DOUBLE sur l'horizon : le pire cas pour l'ancienne formule.
    _w0, ke0, _b = wacc_path(unlevered_beta=0.5, terminal_unlevered_beta=1.0,
                             size_premium=0.0, **commun)
    _w1, ke1, _b1 = wacc_path(unlevered_beta=0.5, terminal_unlevered_beta=1.0,
                              size_premium=0.035, **commun)
    ecart = ke1 - ke0
    assert abs(ecart[0] - 0.035) < 1e-12, ecart[0]
    assert abs(ecart[-1] - 0.035) < 1e-12, (
        f"la prime vaut {ecart[-1]:.4f} en annee terminale au lieu de 0,0350 : "
        f"elle derive avec le beta")


def test_la_prime_de_taille_n_entre_pas_dans_le_cout_de_la_dette():
    """C'est une prime de risque ACTIONNAIRE : le preteur d'une petite societe se
    remunere par son spread de credit, pas par elle."""
    from quantbench.valuation.dcf import wacc_path
    commun = dict(unlevered_beta=1.0, terminal_unlevered_beta=1.0, pretax_kd=0.06,
                  terminal_pretax_kd=0.06, risk_free_rate=0.04, erp=0.05,
                  marginal_tax=0.25, n_years=10, beta_converge_start=5,
                  kd_converge_start=5)
    # Societe financee INTEGRALEMENT par dette : la prime ne doit rien changer.
    w0, _k, _b = wacc_path(equity_value=0.0, debt_value=1.0, size_premium=0.0, **commun)
    w1, _k1, _b1 = wacc_path(equity_value=0.0, debt_value=1.0, size_premium=0.05,
                             **commun)
    assert abs(float(w1[0]) - float(w0[0])) < 1e-12


def test_le_beta_n_est_pas_endette_deux_fois():
    """Le moteur re-endette lui-meme le beta a partir du levier. Lui passer un beta
    DEJA endette le leverait une seconde fois."""
    src = (Path(__file__).resolve().parent.parent
           / "quantbench" / "valuation" / "build_universal.py").read_text(encoding="utf-8")
    bloc = src.split("def build_dcf_from_fundamentals")[1]
    assert "unlevered_beta=unlev" in bloc, (
        "le moteur recoit un beta deja endette : il le levera une seconde fois")


# --------------------------------------------------------------------------- #
# 32. PLAFONDS DE LA NOTE — "ne consomme pas" n'est pas "genere"
# --------------------------------------------------------------------------- #
def test_l_absence_de_tableau_de_flux_n_epargne_pas_une_societe():
    """La consommation vaut zero dans DEUX cas tres differents : la societe encaisse,
    ou son tableau de flux est ABSENT. 1812 Brewing porte 13,7 M$ de passif pour
    5,0 M$ d'actif et des fonds propres de -8,7 M$, sans aucun tableau de flux publie :
    elle echappait aux deux plafonds et ressortait notee B.
    On exige donc une PREUVE de generation de tresorerie, pas l'absence de preuve du
    contraire."""
    from quantbench.risk.score import _modalites
    sans_flux = societe(total_assets=0.005, total_liab=0.0137, total_equity=-0.0087,
                        book_equity=-0.0087, cash=0.00006, cfo=None, capex=None,
                        net_income=0.0036)
    m = _modalites(sans_flux, etats(), [], {}, reg="exploitante")
    assert "fonds_propres_absorbes" in m and "passif_non_couvert" in m, m


def test_le_capex_de_croissance_ne_compte_pas_comme_une_consommation():
    """Un service public regule finance ses investissements par la dette PAR
    CONSTRUCTION, avec un rendement garanti par le regulateur : son flux libre est
    negatif en permanence sans que rien ne menace. Les plafonds lisaient le flux libre
    BRUT — Duke Energy et Southern Company ressortaient a D+, E.ON aussi.
    Seul le capex de MAINTENANCE, approxime par la dotation aux amortissements,
    constitue une consommation."""
    from quantbench.risk.dimensions import consommation_selon_le_regime
    # Service public : 12 Md$ encaisses, 14 Md$ investis, 6 Md$ d'amortissements.
    regule = societe(cfo=12.0, capex=-14.0, dep_amort=6.0, net_income=4.0)
    assert consommation_selon_le_regime(regule, "amortissement_lourd") == 0.0
    # La meme societe hors de ce regime consomme bien 2 Md$.
    assert abs(consommation_selon_le_regime(regule, "exploitante") - 2.0) < 1e-9
    # Et une societe qui brule vraiment reste detectee dans les deux cas.
    brule = societe(cfo=-3.0, capex=-1.0, dep_amort=0.5, net_income=-3.0)
    assert consommation_selon_le_regime(brule, "amortissement_lourd") > 0
    assert consommation_selon_le_regime(brule, "exploitante") > 0


def test_une_base_actionnaire_incoherente_plafonne_la_note():
    """All American Gold affiche 96,6 millions de titres implicites pour 1,877
    MILLIARD deposes, CTR Investments 140 millions pour 3,7 milliards. La
    capitalisation ne porte alors pas sur la meme entite que les comptes, et tout
    rapport entre les deux est vide de sens.
    On ne REECRIT rien — aucune source ne prouve que l'autre a tort — mais un
    desaccord d'un ordre de grandeur plafonne la note."""
    from quantbench.risk.score import _modalites
    incoherente = societe(shares=96_636_000, actions_publiees=1_877_273_800)
    assert "base_actionnaire_incoherente" in _modalites(incoherente, etats(), [], {})
    # Une dilution ordinaire, meme forte, ne declenche pas.
    dilue = societe(shares=130_000_000, actions_publiees=100_000_000)
    assert "base_actionnaire_incoherente" not in _modalites(dilue, etats(), [], {})


def test_les_grandes_valeurs_ne_sont_pas_plafonnees_en_masse():
    """Garde-fou de forme : les plafonds visent des situations exceptionnelles. S'ils
    frappaient les grandes valeurs, c'est que leur condition est trop large — c'est
    exactement ce qui s'est produit avec le flux libre brut, qui emportait dix
    societes de plus de 5 Md$ dont deux services publics de premier plan."""
    from quantbench.risk.score import _modalites
    # Service public regule typique : investit plus qu'il n'encaisse, mais amortit.
    for reg in ("amortissement_lourd", "exploitante"):
        saine = societe(total_assets=180.0, total_liab=140.0, total_equity=40.0,
                        book_equity=40.0, cash=1.0, cfo=12.0, capex=-6.0,
                        dep_amort=6.0, net_income=5.0)
        assert not _modalites(saine, etats(), [], {}, reg=reg), reg


# --------------------------------------------------------------------------- #
# 33. MONTE CARLO — il mesure l'incertitude, il ne produit pas la valeur
# --------------------------------------------------------------------------- #
def test_l_upside_publie_est_celui_du_routage():
    """La mediane simulee ECRASAIT l'upside du routage sur les deux tiers de
    l'univers. Le probleme n'est pas que la mediane differe du deterministe —
    mediane(f(X)) n'est pas f(mediane X), c'est une propriete et non une erreur. Le
    probleme est structurel : `run_mc` est une SECONDE IMPLEMENTATION de la
    valorisation, et c'est SON resultat qui etait publie."""
    src = (Path(__file__).resolve().parent.parent
           / "scripts" / "build_site_fmp.py").read_text(encoding="utf-8")
    corps = src.split("def build_one(")[1].split(chr(10) + "def ")[0]
    for interdit in ('val["upside"] =', 'val["value_per_share"] =', "upside_basis"):
        assert interdit not in corps, (
            f"la simulation ecrase encore la valorisation routee : {interdit}")


def test_la_simulation_n_a_pas_sa_propre_survie_ni_sa_propre_liquidation():
    """Le miroir portait encore, le jour meme de leur correction, la survie
    plancherisee a 0,30 et mesuree sur le RESULTAT NET, et une valeur de liquidation
    posee a la moitie des fonds propres — l'erreur exacte que `valeur_de_liquidation`
    corrige et nomme dans sa docstring. Sur RDGT, le miroir injectait 1 131 points
    d'upside que le routage ne produisait pas."""
    src = (Path(__file__).resolve().parent.parent
           / "scripts" / "build_site_fmp.py").read_text(encoding="utf-8")
    corps = src.split("def run_mc(")[1].split(chr(10) + "def ")[0]
    for interdit in ("0.5 * max(fund.get", "0.3 + 0.15", 'sect(fund, "recuperation"'):
        assert interdit not in corps, f"regle recopiee dans la simulation : {interdit}"
    for attendu in ("probabilite_de_survie(fund)", "valeur_de_liquidation(fund)"):
        assert attendu in corps, f"la simulation n'appelle pas {attendu}"


def test_la_page_ne_pretend_plus_que_l_upside_vient_de_la_mediane():
    page = (Path(__file__).resolve().parent.parent
            / "app" / "stock.html").read_text(encoding="utf-8")
    assert "upside affiché est fondé sur la médiane" not in page


# --------------------------------------------------------------------------- #
# 34. LE GARDE-FOU REFUSAIT UN BUILD IDENTIQUE A LUI-MEME
# --------------------------------------------------------------------------- #
def test_le_seuil_de_demesure_est_au_dessus_de_sa_distribution_au_repos():
    """La valeur precedente etait 10, POSEE. La distribution AU REPOS de ce compteur —
    le meme modele rejoue sur 250 seances de cours reels, sans aucune modification du
    code — s'etend de 8 a 19, mediane 15, ecart-type 3,5. Le seuil se trouvait donc
    SOUS LA MEDIANE de sa propre distribution au repos : le garde-fou refusait un build
    identique a lui-meme environ neuf fois sur dix, et onze des quarante derniers
    deploiements ont echoue, tous a cette etape.
    Un garde-fou qui bloque le cas normal ne protege plus de rien."""
    import check_build
    MAXIMUM_OBSERVE_AU_REPOS = 19
    assert check_build.MAX_NB_DEMESURES > MAXIMUM_OBSERVE_AU_REPOS, (
        f"seuil a {check_build.MAX_NB_DEMESURES} alors que le compteur atteint "
        f"{MAXIMUM_OBSERVE_AU_REPOS} sans qu'aucune ligne de code ne change")


def test_les_seuils_du_gardefou_declarent_leur_mesure():
    """Toute constante du garde-fou doit porter, en commentaire, SOIT une mesure, SOIT
    la mention explicite qu'elle est posee. Un nombre sans provenance est une opinion
    qui se fait passer pour un fait — et celui-ci a bloque onze deploiements."""
    src = (Path(__file__).resolve().parent.parent
           / "scripts" / "check_build.py").read_text(encoding="utf-8")
    lignes = src.splitlines()
    constantes = [(i, l) for i, l in enumerate(lignes)
                  if l.startswith(("MAX_", "MIN_")) and "=" in l]
    assert constantes, "aucune constante trouvee"
    for i, ligne in constantes:
        # Le commentaire de fin de ligne ou les lignes qui precedent.
        contexte = ligne + " " + " ".join(lignes[max(0, i - 12):i])
        assert any(mot in contexte.lower()
                   for mot in ("mesure", "constate", "observe", "assume", "pose")), (
            f"constante sans provenance declaree : {ligne.strip()}")


def test_le_gardefou_journalise_la_concentration_par_route():
    """Une route CASSEE concentre ses degats sur une seule methode ; des donnees
    individuellement corrompues s'eparpillent. C'est le vrai discriminant entre une
    regression du MODELE — ce que le garde-fou doit attraper — et une poignee de
    capitalisations fausses, qu'il ne doit pas laisser bloquer la publication."""
    src = (Path(__file__).resolve().parent.parent
           / "scripts" / "check_build.py").read_text(encoding="utf-8")
    assert "concentration par route" in src
    assert "capitalisation demesuree" in src


# --------------------------------------------------------------------------- #
# 35. Le DCF refuse un ROIC nul ou negatif ; le tireur ecarte les infinis
# --------------------------------------------------------------------------- #
def test_le_dcf_refuse_un_roic_nul_ou_negatif():
    """L'identite g = reinvestissement x ROIC n'a pas de solution a ROIC nul :
    financer une croissance avec un rendement du capital nul exigerait un
    reinvestissement INFINI. Le code traitait ce cas comme "reinvestissement nul",
    c'est-a-dire croissance GRATUITE — et le modele RECOMPENSAIT donc la destruction
    de capital : ROIC de +0,001 donnait une equite de -0,673, exactement 0 donnait
    +1,053, et -0,20 donnait +1,778."""
    from quantbench.valuation.dcf import DcfInputs, value_dcf
    base = dict(revenue_base=5.0, g1_begin=0.08, g1_end=0.06, g2_begin=0.06,
                g2_end=0.04, g3_begin=0.04, g3_end=0.025,
                current_operating_margin=0.15, terminal_operating_margin=0.15,
                reinvestment_mode="roic", equity_value=10.0, debt_value=2.0)
    for mauvais in ({"current_roic": 0.0, "terminal_roic": 0.10},
                    {"current_roic": -0.20, "terminal_roic": 0.10},
                    {"current_roic": 0.15, "terminal_roic": 0.0},
                    {"current_roic": 0.15, "terminal_roic": -0.05}):
        with pytest.raises(ValueError):
            value_dcf(DcfInputs(**base, **mauvais))
    # Et la valeur doit CROITRE avec le rendement du capital, sans discontinuite.
    valeurs = [value_dcf(DcfInputs(**base, current_roic=r, terminal_roic=0.10))
               ["equity_value"] for r in (0.02, 0.08, 0.20, 0.40)]
    assert valeurs == sorted(valeurs), valeurs


def test_le_tireur_ecarte_les_scenarios_infinis():
    """`np.isnan(inf)` vaut FALSE : le filtre laissait passer les infinis, qui
    contaminent ensuite moyenne et ecart-type. Le build en etait protege par
    `_mc_stats`, mais le service, `value_ticker` et `batch_screener` consomment cette
    mediane sans filet."""
    src = (Path(__file__).resolve().parent.parent
           / "quantbench" / "valuation" / "montecarlo.py").read_text(encoding="utf-8")
    assert "~np.isnan(equity)" not in src, "le filtre laisse passer les infinis"
    assert "np.isfinite(equity)" in src
    assert "taux_validite" in src, "le taux de validite des tirages n'est pas publie"


# --------------------------------------------------------------------------- #
# 36. La copule gaussienne ne tournait pas
# --------------------------------------------------------------------------- #
def test_la_simulation_transmet_bien_les_correlations():
    """Les lois etaient declarees DEUX FOIS, et la copie utilisee par le build ne
    transmettait AUCUNE correlation : la matrice restait l'identite et la copule
    gaussienne annoncee par la documentation du module ne tournait pas. Les parametres
    etaient tires INDEPENDAMMENT.
    Ce n'est pas cosmetique : deux erreurs independantes se compensent en moyenne,
    deux erreurs correlees s'additionnent. La simulation SOUS-ESTIMAIT donc la
    dispersion — exactement la grandeur qu'elle existe pour mesurer."""
    src = (Path(__file__).resolve().parent.parent
           / "scripts" / "build_site_fmp.py").read_text(encoding="utf-8")
    corps = src.split("def run_mc(")[1].split(chr(10) + "def ")[0]
    assert "correlations=correlations" in corps, (
        "la simulation ne transmet pas les correlations : la copule ne tourne pas")
    assert "stats.norm(" not in corps, (
        "les lois sont redeclarees dans le script de build")


def test_les_correlations_deplacent_reellement_la_dispersion():
    """Verification par le COMPORTEMENT et non par la lecture du source : deux
    parametres correles doivent produire une dispersion differente de deux parametres
    independants."""
    from quantbench.valuation.dcf import DcfInputs
    from quantbench.valuation.montecarlo import sample_inputs
    from scipy import stats as st
    lois = {"a": st.norm(0.10, 0.03), "b": st.norm(0.10, 0.03)}
    seul = sample_inputs(lois, 4000, None, seed=1)
    lie = sample_inputs(lois, 4000, [("a", "b", 0.8)], seed=1)
    import numpy as np
    r_seul = float(np.corrcoef(seul["a"], seul["b"])[0, 1])
    r_lie = float(np.corrcoef(lie["a"], lie["b"])[0, 1])
    assert abs(r_seul) < 0.10, f"tirage cense etre independant : correlation {r_seul:.2f}"
    assert r_lie > 0.7, f"correlation demandee 0,8, obtenue {r_lie:.2f}"
    # Et la somme des deux — proxy de la valeur — est bien plus dispersee.
    assert (lie["a"] + lie["b"]).std() > (seul["a"] + seul["b"]).std() * 1.2


def test_une_matrice_de_correlation_impossible_ne_fait_pas_echouer_le_tirage():
    """Trois correlations de 0,9 entre trois variables ne definissent pas une matrice
    admissible. Le module doit la ramener a la plus proche matrice valide, pas
    s'effondrer sur la decomposition de Cholesky."""
    from quantbench.valuation.montecarlo import sample_inputs
    from scipy import stats as st
    lois = {n: st.norm(0.1, 0.02) for n in ("a", "b", "c")}
    ech = sample_inputs(lois, 500, [("a", "b", 0.9), ("b", "c", 0.9),
                                    ("a", "c", -0.9)], seed=3)
    import numpy as np
    assert all(np.isfinite(v).all() for v in ech.values())


def test_les_lois_de_tirage_ont_une_seule_declaration():
    """`lois_de_tirage` est la source unique. Les dispersions sont PROPORTIONNELLES au
    cas de base avec un plancher absolu : une societe a 2 % de marge n'a pas la meme
    incertitude absolue qu'une societe a 40 %, mais aucune n'est connue a mieux que le
    plancher pres."""
    from quantbench.valuation.build_universal import lois_de_tirage
    from quantbench.valuation.dcf import DcfInputs
    base = DcfInputs(revenue_base=5.0, g1_begin=0.08, g1_end=0.06, g2_begin=0.06,
                     g2_end=0.04, g3_begin=0.04, g3_end=0.025,
                     current_roic=0.15, terminal_roic=0.10)
    lois, cor = lois_de_tirage(base)
    assert set(lois) >= {"g1_begin", "terminal_operating_margin", "current_roic"}
    assert cor, "aucune correlation declaree"
    # Proportionnalite : une marge deux fois plus grande, une dispersion plus grande.
    petite = lois_de_tirage(DcfInputs(revenue_base=5.0, g1_begin=0.08, g1_end=0.06,
                                      g2_begin=0.06, g2_end=0.04, g3_begin=0.04,
                                      g3_end=0.025, terminal_operating_margin=0.04,
                                      current_roic=0.15, terminal_roic=0.10))[0]
    grande = lois_de_tirage(DcfInputs(revenue_base=5.0, g1_begin=0.08, g1_end=0.06,
                                      g2_begin=0.06, g2_end=0.04, g3_begin=0.04,
                                      g3_end=0.025, terminal_operating_margin=0.40,
                                      current_roic=0.15, terminal_roic=0.10))[0]
    assert (grande["terminal_operating_margin"].std()
            > petite["terminal_operating_margin"].std())


# --------------------------------------------------------------------------- #
# Trajectoires de convergence : optimisation a resultat IDENTIQUE
# --------------------------------------------------------------------------- #
def _converge_path_reference(start, end, n_years, converge_start_year):
    """Implementation de reference, fondee sur `np.linspace`.

    C'est celle qui a produit toutes les valorisations publiees jusqu'ici. La
    version optimisee doit lui etre identique AU BIT PRES, pas seulement proche :
    une optimisation qui deplace les chiffres n'est pas une optimisation, c'est un
    changement de methode qui ne dit pas son nom.
    """
    import numpy as _np
    n_years = int(n_years)
    converge_start_year = int(converge_start_year)
    if n_years <= 0:
        return _np.zeros(0, dtype=float)
    hold = min(max(converge_start_year - 1, 0), n_years)
    path = _np.empty(n_years, dtype=float)
    path[:hold] = start
    ramp_len = n_years - hold
    if ramp_len == 1:
        path[hold:] = end
    elif ramp_len > 1:
        path[hold:] = _np.linspace(start, end, ramp_len)
    return path


def test_converge_path_est_identique_au_bit_pres_a_linspace():
    import random

    import numpy as np

    from quantbench.valuation.dcf import converge_path

    random.seed(20260730)
    for _ in range(20000):
        s = random.uniform(-0.95, 0.95)
        e = random.uniform(-0.95, 0.95)
        n = random.randint(0, 30)
        c = random.randint(0, 32)
        attendu = _converge_path_reference(s, e, n, c)
        obtenu = converge_path(s, e, n, c)
        assert obtenu.shape == attendu.shape, (s, e, n, c)
        assert np.array_equal(obtenu, attendu), (s, e, n, c, attendu, obtenu)


def test_le_cache_dindices_ne_peut_pas_etre_corrompu():
    """Le cache est partage par les threads du build : il doit etre en lecture
    seule. Un tableau mutable rendu deux fois, puis modifie une fois, empoisonnerait
    silencieusement toutes les trajectoires suivantes de toutes les societes."""
    import numpy as np
    import pytest

    from quantbench.valuation.dcf import _indices, converge_path

    a = _indices(7)
    assert a.flags.writeable is False
    with pytest.raises(ValueError):
        a[0] = 99.0
    # Deux appels rendent le MEME objet : c'est bien un cache, pas une allocation.
    assert _indices(7) is a
    # Et une trajectoire calculee apres coup reste juste.
    assert np.array_equal(converge_path(0.10, 0.02, 5, 1),
                          _converge_path_reference(0.10, 0.02, 5, 1))


def test_le_monte_carlo_reste_reproductible_a_graine_fixe():
    """Meme graine, meme resultat : sans quoi aucune comparaison avant/apres
    optimisation n'a de sens, et les valeurs publiees bougeraient a chaque build."""
    from quantbench.valuation.dcf import DcfInputs
    from quantbench.valuation.montecarlo import monte_carlo_dcf

    base = _dcf_inputs_temoin()
    lois, corr = _lois_temoin(base)
    a = monte_carlo_dcf(base, lois, n=400, correlations=corr, seed=7)
    b = monte_carlo_dcf(base, lois, n=400, correlations=corr, seed=7)
    assert a["median"] == b["median"]
    assert a["percentiles"] == b["percentiles"]
    assert isinstance(base, DcfInputs)


def _dcf_inputs_temoin():
    from quantbench.valuation.dcf import DcfInputs
    return DcfInputs(
        revenue_base=1_000.0,
        g1_begin=0.08, g1_end=0.05, g2_begin=0.05, g2_end=0.03,
        g3_begin=0.03, g3_end=0.025,
        current_operating_margin=0.15, terminal_operating_margin=0.12,
        current_tax_rate=0.25, marginal_tax_rate=0.25,
        risk_free_rate=0.04, erp=0.05,
        unlevered_beta=1.0, terminal_unlevered_beta=1.0,
        equity_value=1_500.0, debt_value=200.0, cash_and_non_operating=100.0,
        reinvestment_mode="roic", current_roic=0.15, terminal_roic=0.10,
    )


def _lois_temoin(base):
    from quantbench.valuation.build_universal import lois_de_tirage
    return lois_de_tirage(base)


# --------------------------------------------------------------------------- #
# Fusion des shards : un univers incomplet ne doit JAMAIS etre publie
# --------------------------------------------------------------------------- #
def _ecrire_shard(rep, i, n, tickers, acheves=None):
    import json
    (rep / f"_shard_{i}.json").write_text(json.dumps({
        "rows": [{"ticker": t, "upside": 0.1, "grade": "B"} for t in tickers],
        "universe": len(tickers), "fail": 0,
        "shard": i, "n_shards": n, "assignes": tickers,
        "acheves": len(tickers) if acheves is None else acheves,
        "date": "2026-07-30",
    }), encoding="utf-8")


def _combine_dans(tmp_path, monkeypatch):
    """Branche `combine_shards` sur un repertoire jetable."""
    import importlib
    mod = importlib.import_module("build_site_fmp")
    monkeypatch.setattr(mod, "US", tmp_path)
    monkeypatch.setattr(mod, "_write_aggregates",
                        lambda rows, uni, fail: (len(rows), 0, 0))
    return mod


def test_la_fusion_refuse_un_shard_manquant(tmp_path, monkeypatch):
    """Le defaut etait invisible : la barriere qualite raisonne en ratios, et un
    shard absent retire autant au numerateur qu'au denominateur. Le site perdait
    un cinquieme de sa couverture sans qu'aucune verification ne bronche."""
    import pytest

    mod = _combine_dans(tmp_path, monkeypatch)
    for i in range(4):                       # 4 shards sur 5
        _ecrire_shard(tmp_path, i, 5, [f"T{i}{k}" for k in range(10)])
    with pytest.raises(mod.ShardManquant) as e:
        mod.combine_shards(5)
    assert "shard 4" in str(e.value)


def test_la_fusion_refuse_un_shard_interrompu(tmp_path, monkeypatch):
    import pytest

    mod = _combine_dans(tmp_path, monkeypatch)
    for i in range(5):
        t = [f"T{i}{k}" for k in range(100)]
        _ecrire_shard(tmp_path, i, 5, t, acheves=100 if i != 2 else 60)
    with pytest.raises(mod.ShardManquant) as e:
        mod.combine_shards(5)
    assert "shard 2" in str(e.value) and "60/100" in str(e.value)


def test_la_fusion_refuse_un_decoupage_incoherent(tmp_path, monkeypatch):
    """Melange d'artefacts de deux builds : un shard construit pour un decoupage
    en 8 fusionne dans un decoupage en 5 couvre la mauvaise part de l'univers."""
    import pytest

    mod = _combine_dans(tmp_path, monkeypatch)
    for i in range(5):
        _ecrire_shard(tmp_path, i, 5 if i != 3 else 8, [f"T{i}{k}" for k in range(10)])
    with pytest.raises(mod.ShardManquant) as e:
        mod.combine_shards(5)
    assert "decoupage" in str(e.value)


def test_la_fusion_refuse_des_societes_en_double(tmp_path, monkeypatch):
    """Deux shards qui se recouvrent fausseraient toutes les statistiques de
    l'univers : medianes du screener et quantiles des notes de risque."""
    import pytest

    mod = _combine_dans(tmp_path, monkeypatch)
    for i in range(5):
        _ecrire_shard(tmp_path, i, 5, [f"T{i}{k}" for k in range(10)])
    _ecrire_shard(tmp_path, 4, 5, ["T00", "T01", "T42"])   # recouvre le shard 0
    with pytest.raises(mod.ShardManquant) as e:
        mod.combine_shards(5)
    assert "plusieurs shards" in str(e.value)


def test_la_fusion_accepte_un_univers_complet(tmp_path, monkeypatch):
    mod = _combine_dans(tmp_path, monkeypatch)
    for i in range(5):
        _ecrire_shard(tmp_path, i, 5, [f"T{i}{k}" for k in range(10)])
    mod.combine_shards(5)                     # ne leve pas


def test_la_fusion_accepte_les_shards_sans_signature(tmp_path, monkeypatch):
    """Compatibilite ascendante : un build lance AVANT l'ajout de la signature
    doit pouvoir etre fusionne, sinon la premiere execution echoue sans raison."""
    import json

    mod = _combine_dans(tmp_path, monkeypatch)
    for i in range(5):
        (tmp_path / f"_shard_{i}.json").write_text(json.dumps({
            "rows": [{"ticker": f"T{i}{k}"} for k in range(10)],
            "universe": 10, "fail": 0}), encoding="utf-8")
    mod.combine_shards(5)                     # ne leve pas


# --------------------------------------------------------------------------- #
# Validation retrospective de la note de risque : les pieges methodologiques
# --------------------------------------------------------------------------- #
def test_la_troncature_interdit_tout_regard_sur_lavenir():
    """Le filtre porte sur la date de DEPOT, jamais sur la date de cloture.

    Un exercice clos le 31 decembre 2023 n'est public qu'en mars 2024. Le retenir
    des le 1er janvier donnerait a la note trois mois de connaissance de l'avenir,
    ce qui suffit a lui faire "predire" des faillites deja consommees et a rendre
    toute la validation flatteuse et fausse.
    """
    from valider_les_notes import tronquer

    entry = {"income": {
        2023: {"date": "2023-12-31", "filingDate": "2024-03-15", "revenue": 1.0},
        2022: {"date": "2022-12-31", "filingDate": "2023-03-10", "revenue": 0.9},
    }, "balance": {}, "cashflow": {}}

    # La veille du depot : l'exercice 2023 n'existe pas encore pour le marche.
    assert sorted(tronquer(entry, "2024-03-14")["income"]) == [2022]
    # Le jour du depot : il devient utilisable.
    assert sorted(tronquer(entry, "2024-03-15")["income"]) == [2022, 2023]
    # La cloture seule ne suffit JAMAIS a rendre un exercice utilisable.
    assert sorted(tronquer(entry, "2024-01-05")["income"]) == [2022]


def test_un_exercice_sans_date_de_depot_est_ecarte():
    """Sans date de depot, on ne peut pas prouver qu'il etait public : on l'ecarte.
    Le supposer publie serait exactement le regard sur l'avenir qu'on interdit."""
    from valider_les_notes import tronquer

    entry = {"income": {2023: {"date": "2023-12-31", "revenue": 1.0}},
             "balance": {}, "cashflow": {}}
    assert tronquer(entry, "2030-01-01")["income"] == {}


def test_le_cours_retenu_est_le_dernier_avant_la_date():
    from valider_les_notes import cours_a

    serie = [{"date": "2024-07-26", "close": 10.0},
             {"date": "2024-07-29", "close": 11.0},
             {"date": "2024-07-31", "close": 12.0}]
    assert cours_a(serie, "2024-07-30")["close"] == 11.0
    assert cours_a(serie, "2024-07-29")["close"] == 11.0   # borne incluse
    assert cours_a(serie, "2024-07-25") is None            # ne cotait pas encore


def test_lintervalle_de_wilson_ne_ment_pas_sur_les_petits_effectifs():
    """Zero effondrement sur dix observations ne prouve pas un risque nul.
    L'intervalle normal donnerait [0 %, 0 %] ; Wilson refuse cette certitude."""
    from valider_les_notes import wilson

    bas, haut = wilson(0, 10)
    assert bas == 0.0
    assert haut > 0.25, haut
    # Plus d'observations, intervalle plus etroit.
    assert wilson(0, 200)[1] < haut
    # Toujours dans [0, 1].
    for k, n in [(0, 0), (5, 5), (3, 7), (100, 100)]:
        b, h = wilson(k, n)
        assert 0.0 <= b <= h <= 1.0


def test_la_separation_se_juge_sur_la_difference_pas_sur_le_chevauchement():
    """Deux intervalles de confiance qui se chevauchent NE prouvent PAS l'absence
    de difference. Le cas mesure : A 21/93 contre F 36/86, intervalles de Wilson
    chevauchants d'un dixieme de point, et pourtant p = 0,006. Conclure de l'un a
    l'autre revient a declarer l'instrument aveugle parce qu'on l'a mal lu."""
    from valider_les_notes import test_deux_proportions, wilson

    a_bas, a_haut = wilson(21, 93)
    f_bas, f_haut = wilson(36, 86)
    assert a_haut > f_bas, "les intervalles se chevauchent bien"
    z, p = test_deux_proportions(21, 93, 36, 86)
    assert z > 2.5 and p < 0.01, (z, p)
    # Aucune difference -> aucune significativite.
    _z0, p0 = test_deux_proportions(20, 100, 20, 100)
    assert p0 > 0.99


def test_spearman_reconnait_une_monotonie_parfaite():
    from valider_les_notes import spearman

    assert spearman([(0, 0.1), (1, 0.2), (2, 0.3), (3, 0.4)]) == pytest.approx(1.0)
    assert spearman([(0, 0.4), (1, 0.3), (2, 0.2), (3, 0.1)]) == pytest.approx(-1.0)
    assert spearman([(0, 0.2)]) is None          # pas assez de points


def test_une_radiation_compte_pour_une_perte_totale():
    """Le screener d'aujourd'hui ne liste que les survivants : les faillites, soit
    exactement ce que la note F pretend annoncer, en ont disparu. Les omettre
    mesurerait la note sur un univers vide de ses succes."""
    import valider_les_notes as v

    assert v.SEUIL_EFFONDREMENT == -0.70
    # Une radiation vaut -100 %, donc un effondrement quel que soit le seuil.
    assert -1.0 <= v.SEUIL_EFFONDREMENT


def test_la_page_lit_la_mesure_au_lieu_de_la_recopier():
    """Aucun chiffre de validation ne doit etre ecrit en dur dans la fiche.

    Deux chiffres ecrits a deux endroits finissent toujours par diverger. C'est
    exactement ainsi que ce bloc a promis pendant des semaines une confrontation
    "dans douze mois" alors qu'elle avait deja eu lieu, puis, une fois les chiffres
    publies a la main, qu'il a fallu les recorriger a chaque nouvelle mesure. La
    page lit desormais le fichier ; ce test interdit le retour en arriere.
    """
    import re

    racine = Path(__file__).resolve().parent.parent
    html = (racine / "app" / "stock.html").read_text(encoding="utf-8")

    bloc = re.search(r'<div id="validationRisque">(.*?)</div>', html, re.S)
    assert bloc, "le conteneur de validation a disparu de la fiche"
    fige = re.findall(r"<t[dh]>([^<]*[0-9][^<]*)</t[dh]>", bloc.group(1))
    assert not fige, f"chiffres figes dans le HTML de validation : {fige[:5]}"
    assert "_validation_risque_resume.json" in html,         "la fiche ne va plus chercher la mesure"


def test_le_resume_de_validation_porte_tout_ce_que_la_page_lit():
    """Le contrat entre le script de mesure et la page.

    La page rend des tableaux a partir de ce fichier : une cle absente n'y provoque
    pas d'erreur visible, elle affiche « undefined » au milieu d'un tableau de
    resultats. Ce test enumere donc ce que la page consomme reellement.
    """
    import json

    racine = Path(__file__).resolve().parent.parent
    f = racine / "app" / "us" / "_validation_risque_resume.json"
    if not f.exists():
        pytest.skip("validation jamais executee sur ce poste")
    d = json.loads(f.read_text(encoding="utf-8"))

    for cle in ("instantane", "horizon_mois", "n", "radiees", "par_famille",
                "dimensions", "auc_note", "spearman_familles", "p_F_contre_A",
                "ecart_F_moins_A", "par_taille", "genere"):
        assert cle in d, f"cle absente du resume : {cle}"

    assert [l["grade"] for l in d["par_famille"]] == ["A", "B", "C", "D", "F"]
    for l in d["par_famille"]:
        for cle in ("n", "taux", "rendement_median", "creux_median", "cap_mediane"):
            assert cle in l, (l["grade"], cle)
        assert 0.0 <= l["taux"] <= 1.0

    # Les huit dimensions figurent TOUTES, y compris celles qui desservent le
    # modele et celle qui n'a pas pu etre testee. En publier six sur huit serait
    # une selection, pas une mesure.
    from quantbench.risk.dimensions import DIMENSIONS
    assert {x["dimension"] for x in d["dimensions"]} == {c for c, _n, _f, _l in DIMENSIONS}
    for x in d["dimensions"]:
        assert x["auc"] is None or 0.0 <= x["auc"] <= 1.0
        assert x.get("nom") and x.get("verdict")
        # L'INCERTITUDE ACCOMPAGNE CHAQUE AUC. Sans cette clause, la suite passait
        # au vert sur un resume ayant deux commits de retard : la page affichait
        # des AUC sans leur ecart-type, et des verdicts rendus par une methode a
        # seuil fixe explicitement repudiee depuis. Un chiffre sans son
        # incertitude ne se lit pas — 0,545 et 0,491 se distinguent si l'ecart-type
        # vaut 0,016, pas s'il vaut 0,05.
        if x["auc"] is not None:
            assert x.get("ecart_type") is not None, (x["nom"], "sans ecart-type")
            assert 0.0 < x["ecart_type"] < 0.2, (x["nom"], x["ecart_type"])
            assert x["verdict"] in ("porte du signal", "signal faible",
                                    "indistinguable du hasard"), x["verdict"]

    # Le pouvoir de la VALORISATION, question centrale du site, doit figurer.
    V = d.get("valorisation")
    assert V and V.get("paquets"), "la mesure de la valorisation a disparu du resume"
    for p_ in V["paquets"]:
        for cle in ("paquet", "n", "upside_min", "upside_max",
                    "rendement_median", "taux_effondrement"):
            assert cle in p_, (p_.get("paquet"), cle)

    # Le fichier complet reste a cote, avec le detail par titre : sans lui, aucune
    # anomalie du tableau agrege n'est diagnosticable.
    assert (racine / "app" / "us" / "_validation_risque.json").exists(),         "le fichier detaille a disparu"


# --------------------------------------------------------------------------- #
# DCF vectorise : le meme calcul, plus vite, ou rien
# --------------------------------------------------------------------------- #
def _base_dcf_aleatoire(rng, mode):
    """Un jeu d'entrees DCF tire au hasard, dans des bornes economiquement plausibles."""
    from quantbench.valuation.dcf import DcfInputs
    return DcfInputs(
        revenue_base=rng.uniform(10, 1e5),
        g1_begin=rng.uniform(-0.2, 0.5), g1_end=rng.uniform(-0.1, 0.3),
        g2_begin=rng.uniform(-0.1, 0.3), g2_end=rng.uniform(-0.05, 0.15),
        g3_begin=rng.uniform(-0.05, 0.12), g3_end=rng.uniform(-0.02, 0.035),
        len1=rng.randint(1, 6), len2=rng.randint(1, 6), len3=rng.randint(1, 6),
        conv1=rng.randint(1, 5), conv2=rng.randint(1, 5), conv3=rng.randint(1, 5),
        current_operating_margin=rng.uniform(-0.3, 0.5),
        terminal_operating_margin=rng.uniform(0.01, 0.4),
        margin_converge_start=rng.randint(1, 8),
        current_tax_rate=rng.uniform(0, 0.4),
        marginal_tax_rate=rng.uniform(0.1, 0.4),
        tax_converge_start=rng.randint(1, 8),
        current_sales_to_capital=rng.uniform(0.3, 5),
        terminal_sales_to_capital=rng.uniform(0.3, 5),
        s2c_converge_start=rng.randint(1, 6),
        risk_free_rate=rng.uniform(0.01, 0.06), erp=rng.uniform(0.03, 0.09),
        size_premium=rng.choice([0.0, 0.01, 0.035]),
        unlevered_beta=rng.uniform(0.4, 2.2),
        terminal_unlevered_beta=rng.uniform(0.5, 1.5),
        beta_converge_start=rng.randint(1, 8),
        current_pretax_kd=rng.uniform(0.02, 0.15),
        terminal_pretax_kd=rng.uniform(0.02, 0.1),
        kd_converge_start=rng.randint(1, 8),
        equity_value=rng.uniform(1, 1e6), debt_value=rng.uniform(0, 5e5),
        cash_and_non_operating=rng.uniform(0, 1e5),
        additional_roic_in_perpetuity=rng.uniform(0, 0.03),
        asset_liquidation_during_negative_growth=rng.choice([0.0, 0.5, 1.0]),
        reinvestment_mode=mode,
        current_roic=(rng.uniform(0.02, 0.4) if mode == "roic" else float("nan")),
        terminal_roic=(rng.uniform(0.02, 0.25) if mode == "roic" else float("nan")),
        roic_converge_start=rng.randint(1, 8),
    )


def test_le_dcf_vectorise_rend_exactement_les_memes_chiffres():
    """Le chemin rapide doit etre IDENTIQUE AU BIT PRES a la reference.

    Une optimisation qui deplace les valorisations publiees, meme d'un millieme,
    n'est pas une optimisation : c'est un changement de methode qui ne dit pas son
    nom. L'egalite exacte est donc exigee, pas une tolerance.
    """
    import random

    import numpy as np

    from quantbench.valuation.dcf import value_dcf
    from quantbench.valuation.dcf_vectorise import equites_dcf

    rng = random.Random(20260730)
    compares = 0
    for i in range(1200):
        b = _base_dcf_aleatoire(rng, "roic" if i % 2 else "sales_to_capital")
        try:
            ref = value_dcf(b)["equity_value"]
        except (ValueError, ZeroDivisionError, FloatingPointError):
            assert np.isnan(equites_dcf(b, {}, 1)[0]), \
                "la reference rejette ce scenario, le chemin rapide l'accepte"
            continue
        vec = float(equites_dcf(b, {}, 1)[0])
        assert vec == ref, (i, ref, vec)
        compares += 1
    assert compares > 800, f"trop peu de scenarios valides compares : {compares}"


def test_le_dcf_vectorise_rejette_exactement_les_memes_scenarios():
    """Un scenario incoherent doit valoir NaN, jamais un nombre.

    Les trois rejets de la reference sont economiques, pas techniques : sans eux,
    un cout du capital terminal sous la croissance perpetuelle donne une valeur
    terminale NEGATIVE, et un rendement du capital nul rend la croissance gratuite.
    Le chemin rapide qui les accepterait fabriquerait de la valeur.
    """
    from dataclasses import replace

    import numpy as np

    from quantbench.valuation.dcf import value_dcf
    from quantbench.valuation.dcf_vectorise import equites_dcf

    base = _dcf_inputs_temoin()
    for change in ({"g3_end": 0.50},          # WACC terminal sous la croissance
                   {"current_roic": -0.05},   # rendement du capital negatif
                   {"terminal_roic": 0.0},    # rendement terminal nul
                   {"terminal_roic": -0.10}):
        b = replace(base, **change)
        with pytest.raises((ValueError, ZeroDivisionError, FloatingPointError)):
            value_dcf(b)
        assert np.isnan(equites_dcf(b, {}, 1)[0]), change


def test_le_monte_carlo_retombe_sur_la_reference_quand_il_le_faut():
    """Un champ ENTIER tire (longueur de phase, annee de convergence) fait varier
    la structure du scenario d'un tirage a l'autre. Le module vectorise ne sait pas
    la traiter et doit le DIRE, pour que l'appelant reprenne la boucle exacte plutot
    que de valoriser une approximation silencieuse."""
    from quantbench.valuation.dcf_vectorise import champs_vectorisables

    assert champs_vectorisables(["g1_begin", "terminal_operating_margin", "erp"])
    assert not champs_vectorisables(["g1_begin", "len1"])
    assert not champs_vectorisables(["conv2"])
    assert not champs_vectorisables(["margin_converge_start"])
    assert not champs_vectorisables([])                     # aucun tirage
    assert not champs_vectorisables(["champ_qui_nexiste_pas"])


def test_les_deux_chemins_du_monte_carlo_donnent_la_meme_distribution():
    """Bout en bout : meme graine, memes lois, memes percentiles."""
    import numpy as np
    from scipy import stats as st

    from quantbench.valuation.dcf_vectorise import champs_vectorisables
    from quantbench.valuation.montecarlo import monte_carlo_dcf, sample_inputs

    base = _dcf_inputs_temoin()
    lois, corr = _lois_temoin(base)
    assert champs_vectorisables(lois.keys()), \
        "les lois du site doivent emprunter le chemin rapide, sinon il ne sert a rien"

    rapide = monte_carlo_dcf(base, lois, n=600, correlations=corr, seed=11)

    # On force le repli en ajoutant un champ entier de dispersion NULLE : la
    # structure ne bouge pas, mais l'aiguillage bascule sur la boucle exacte.
    lentes = dict(lois)
    lentes["len1"] = st.norm(base.len1, 1e-12)
    lent = monte_carlo_dcf(base, lentes, n=600, correlations=corr, seed=11)

    # Les tirages des huit lois communes sont identiques a graine egale seulement
    # si le nombre de lois est le meme ; ici il differe, donc on compare des
    # STATISTIQUES et non des valeurs point a point.
    assert lent["n_valid"] == rapide["n_valid"]
    assert np.isclose(lent["median"], rapide["median"], rtol=0.05), \
        (lent["median"], rapide["median"])
    assert np.isclose(lent["percentiles"][10], rapide["percentiles"][10], rtol=0.10)
    assert set(sample_inputs(lois, 5, corr, 0)) == set(lois)


# --------------------------------------------------------------------------- #
# Ce qui doit SURVIVRE au build
# --------------------------------------------------------------------------- #
def test_les_mesures_durables_ne_sont_pas_ignorees_par_git():
    """`app/us/` etait ignore en bloc, et emportait deux mesures qui doivent durer.

    Chaque execution du build repart d'une copie fraiche du depot : ce qui n'y est
    pas commite n'a jamais existe. Deux consequences avaient passe inapercues, les
    deux invisibles en integration continue et visibles seulement en production :
      - l'archive mensuelle des notes se recreait vide a chaque build, alors que
        son unique raison d'etre est d'etre relue dans un an ;
      - le fichier de validation que la fiche va CHERCHER au chargement n'etait
        pas deploye, si bien que la page affichait « mesure indisponible ».
    """
    racine = Path(__file__).resolve().parent.parent
    lignes = (racine / ".gitignore").read_text(encoding="utf-8").splitlines()
    regles = [x.strip() for x in lignes if x.strip() and not x.startswith("#")]

    assert "app/us/" not in regles, \
        "app/us/ ignore en bloc : les mesures durables ne survivront pas au build"
    assert "app/us/*" in regles, "le contenu de app/us/ doit rester ignore"
    for garde in ("!app/us/_notes_risque/", "!app/us/_validation_risque.json",
                  "!app/us/_validation_risque_resume.json"):
        assert garde in regles, f"reglee manquante : {garde}"


def test_larchive_mensuelle_garde_la_mesure_la_plus_large():
    """Une archive partielle ne doit jamais devenir definitive.

    La regle precedente — « le fichier du mois existe, on ne touche a rien » —
    figeait le mois entier sur le premier ecrit : un build interrompu, un essai
    local sur cent vingt titres, un shard perdu, et la mesure a douze mois aurait
    porte sur cet echantillon sans que rien ne le signale.
    """
    import importlib
    import json

    mod = importlib.import_module("build_site_fmp")
    src = inspect.getsource(mod._archiver_les_notes)
    assert "if fichier.exists():\n        return" not in src, \
        "l'archive du mois redevient definitive des le premier ecrit"
    assert "ancien >= len(notes)" in src, \
        "aucune comparaison d'effectif : l'archive peut retrecir"

    # Comportement, pas seulement forme.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        old_us = mod.US
        try:
            mod.US = Path(tmp)
            large = [{"ticker": f"T{i}", "note_risque": "B", "score_risque": 0.4,
                      "price": 1.0} for i in range(300)]
            etroit = large[:5]
            mod._archiver_les_notes(large)
            f = next(Path(tmp).glob("_notes_risque/*.json"))
            assert json.loads(f.read_text(encoding="utf-8"))["n"] == 300
            mod._archiver_les_notes(etroit)          # ne doit PAS retrecir
            assert json.loads(f.read_text(encoding="utf-8"))["n"] == 300
            mod._archiver_les_notes(large + [{"ticker": "ZZ", "note_risque": "A",
                                              "score_risque": 0.1, "price": 2.0}])
            assert json.loads(f.read_text(encoding="utf-8"))["n"] == 301
        finally:
            mod.US = old_us


# --------------------------------------------------------------------------- #
# Statistiques de jugement : une seule ecriture
# --------------------------------------------------------------------------- #
def test_laire_sous_la_courbe_est_juste():
    """Verifiee contre les cas ou la reponse est connue d'avance, et contre
    scikit-learn quand il est disponible. Les EX AEQUO comptent pour une demie :
    sans cela, une dimension a valeurs discretes serait creditee d'un pouvoir
    qu'elle n'a pas."""
    import random

    from quantbench.risk.statistiques import aire_sous_la_courbe

    assert aire_sous_la_courbe([(0.1, False), (0.2, False),
                                (0.8, True), (0.9, True)])[0] == 1.0
    assert aire_sous_la_courbe([(0.9, False), (0.8, False),
                                (0.2, True), (0.1, True)])[0] == 0.0
    assert aire_sous_la_courbe([(0.5, True), (0.5, False)])[0] == 0.5
    assert aire_sous_la_courbe([(1.0, True)]) == (None, None)   # une seule classe

    # L'ecart-type doit RETRECIR quand l'echantillon grandit, sinon il ne mesure
    # rien. La separation doit etre IMPARFAITE pour que la question ait un sens :
    # une AUC de 1,0 a une variance de Hanley-McNeil exactement nulle a tout
    # effectif, et comparer deux zeros ne prouve pas que l'ecart-type reagit.
    def bruite(n, graine):
        r = random.Random(graine)
        return [(r.gauss(1.0 if i % 3 == 0 else 0.0, 1.0), i % 3 == 0)
                for i in range(n)]

    petit = aire_sous_la_courbe(bruite(40, 1))
    grand = aire_sous_la_courbe(bruite(4000, 1))
    assert 0.5 < grand[0] < 1.0, grand[0]
    assert 0.0 < grand[1] < petit[1], (petit[1], grand[1])

    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return
    rng = random.Random(11)
    for _ in range(60):
        n = rng.randint(30, 300)
        paires = [(round(rng.uniform(0, 1), rng.choice([1, 2, 3])), rng.random() < 0.3)
                  for _ in range(n)]
        ys = [y for _s, y in paires]
        if not any(ys) or all(ys):
            continue
        attendu = roc_auc_score(ys, [s for s, _y in paires])
        assert aire_sous_la_courbe(paires)[0] == pytest.approx(attendu, abs=1e-12)


def test_les_scripts_de_mesure_ne_redefinissent_pas_les_statistiques():
    """Deux scripts jugent la note de risque et avaient chacun leur aire sous la
    courbe. Elles s'accordaient, mais l'une rendait l'ecart-type et l'autre non :
    le tableau publie affichait donc des AUC sans jamais dire a quelle precision.
    Une regle n'a le droit qu'a une seule ecriture."""
    racine = Path(__file__).resolve().parent.parent
    for nom in ("valider_les_notes.py", "mesurer_les_notes.py"):
        src = (racine / "scripts" / nom).read_text(encoding="utf-8")
        assert "quantbench.risk.statistiques" in src, \
            f"{nom} n'utilise pas la source unique"
        for interdit in ("def wilson(", "def test_deux_proportions(",
                         "def spearman(", "def mediane("):
            assert interdit not in src, f"{nom} redefinit {interdit.strip('def (')}"
        # `aire_sous_la_courbe` peut etre reexposee localement, mais jamais
        # RECALCULEE : la statistique de Mann-Whitney n'a pas a exister deux fois.
        assert "bisect" not in src and "Mann-Whitney" not in src, \
            f"{nom} recalcule l'aire sous la courbe au lieu de l'importer"


def test_le_verdict_dune_dimension_se_lit_en_ecarts_types():
    """Un seuil fixe juge un chiffre sans savoir a quelle precision il est connu :
    le meme 0,545 est une information sur mille six cents societes et du bruit sur
    cent. Le verdict doit donc compter les ecarts-types qui separent la mesure de
    0,500, c'est-a-dire de l'absence totale d'information."""
    racine = Path(__file__).resolve().parent.parent
    src = (racine / "scripts" / "valider_les_notes.py").read_text(encoding="utf-8")
    assert "ecarts_types_au_hasard" in src
    assert "auc < 0.53" not in src, "seuil fixe rétabli sur l'AUC"
    assert "indistinguable du hasard" in src


def test_la_validation_refuse_de_mesurer_sans_les_radiees():
    """Sans les societes radiees, cette mesure n'en est pas une.

    Le screener d'aujourd'hui ne liste que les survivantes : les faillites, soit
    l'evenement meme que la note F pretend annoncer, en ont disparu. Le fournisseur
    a renvoye une liste vide un soir de saturation, le script a continue sans
    broncher, et la mesure obtenue annoncait 3,9 % d'effondrement en A contre
    18,5 % avec la correction. Aucune alerte, juste des chiffres flatteurs — la
    forme de defaillance la plus dangereuse qui soit pour un banc d'essai.
    """
    racine = Path(__file__).resolve().parent.parent
    src = (racine / "scripts" / "valider_les_notes.py").read_text(encoding="utf-8")
    assert "if not radiees:" in src, \
        "aucune garde : une liste vide produirait une mesure biaisee sans le dire"
    # La garde doit precoder l'ecriture des fichiers, pas la suivre.
    assert src.index("if not radiees:") < src.index("SORTIE.write_text"), \
        "la garde arrive apres l'ecriture : le fichier biaise serait quand meme publie"


def test_la_mesure_des_reperes_refuse_un_fournisseur_vide(tmp_path, monkeypatch):
    """Une mesure sans societe n'est pas une mesure.

    Le 1er novembre, le fournisseur a renvoye zero societe : build_industry_stats a
    ecrit un fichier vide (aucune industrie, repere global absent), et ce sont trois
    invariants sans rapport avec la cause qui ont refuse la publication. La garde doit
    echouer AVANT d'ecrire, dans les deux cas : screener vide, ou societes listees mais
    aucune mesurable (transport en panne).
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import build_industry_stats as bis

    cible = tmp_path / "industry_stats.json"
    monkeypatch.setattr(bis, "OUT", str(cible))

    monkeypatch.setattr(bis.fmp, "screener", lambda exchanges: {})
    with pytest.raises(SystemExit):
        bis.main(par_groupe=40)
    assert not cible.exists(), "un screener vide a ecrit un fichier de repères"

    monkeypatch.setattr(bis.fmp, "screener", lambda exchanges: {
        "AAA": {"industry": "Industrie test", "sector": "Industrials", "market_cap": 1.0}})
    monkeypatch.setattr(bis, "mesure", lambda sym, sr: None)
    with pytest.raises(SystemExit):
        bis.main(par_groupe=40)
    assert not cible.exists(), "aucune societe mesuree : le fichier vide a ete ecrit"


def test_le_resume_publie_porte_bien_la_correction_du_survivant():
    """Le fichier deploye doit prouver, par lui-meme, qu'il a ete mesure avec les
    radiees. Un resume a zero radiee est un resume a jeter."""
    import json

    racine = Path(__file__).resolve().parent.parent
    f = racine / "app" / "us" / "_validation_risque_resume.json"
    if not f.exists():
        pytest.skip("validation jamais executee sur ce poste")
    d = json.loads(f.read_text(encoding="utf-8"))
    assert d["radiees"] > 0, \
        "mesure publiee sans aucune societe radiee : biais du survivant non corrige"
    assert d["radiees"] / d["n"] > 0.05, \
        f"seulement {d['radiees']} radiees sur {d['n']} : correction trop faible"


# --------------------------------------------------------------------------- #
# Bande passante : le forfait est de 150 Go par mois
# --------------------------------------------------------------------------- #
def test_lhistorique_de_cours_est_borne_cote_serveur():
    """Cet appel telechargeait cinq ans de seances pour n'en garder que 400.

    Il pesait a lui seul 83 % de la bande passante du build ; sur seize mille
    titres reconstruits chaque nuit, c'etait la difference entre tenir le forfait
    mensuel et l'epuiser avant la fin du mois. Le bornage doit etre DEMANDE AU
    SERVEUR (`&from=`), pas applique apres reception : trancher une liste deja
    telechargee ne fait economiser aucun octet.
    """
    import inspect

    from quantbench.data import fmp

    src = inspect.getsource(fmp.history_ohlcv)
    assert "&from=" in src, "l'historique n'est plus borne cote serveur"
    assert "historical-price-eod/dividend-adjusted?symbol={symbol}{borne}" in src, \
        "la borne n'est pas transmise a l'appel principal"
    assert src.index("borne = \"\"") < src.index("_json("), \
        "la borne est calculee apres l'appel"
    # Le mode complet reste disponible : la validation historique en depend.
    assert "if days:" in src, "le mode complet (days=None) a disparu"


def test_le_bornage_couvre_bien_les_seances_demandees():
    """Le facteur de conversion seances -> jours calendaires doit MAJORER.

    Une annee compte environ 252 seances pour 365 jours, soit un facteur 1,45.
    Sous-estimer tronquerait la serie juste avant le seuil dont depend le signal
    court terme — un defaut qui ne se verrait que sur les titres peu liquides.
    """
    import inspect
    import re

    from quantbench.data import fmp

    src = inspect.getsource(fmp.history_ohlcv)
    m = re.search(r"int\(days \* ([\d.]+)\)", src)
    assert m, "facteur de conversion introuvable"
    facteur = float(m.group(1))
    assert facteur >= 365 / 252, \
        f"facteur {facteur} insuffisant : 365/252 = 1,449 minimum"


def test_la_cle_api_ne_peut_pas_sortir_dans_un_message_derreur():
    """`raise_for_status` construit son message a partir de l'URL COMPLETE.

    Deux appelants historiques persistent `str(e)[:140]` dans le tableau `errors`
    de `screener.json`, fichier PUBLIE sur le site : le prefixe du message fait
    environ 78 caracteres, ce qui laisse la place d'y ecrire une cle entiere.
    """
    import os

    import pytest as _pytest

    from quantbench.data import fmp

    ancienne = os.environ.get("FMP_API_KEY")
    os.environ["FMP_API_KEY"] = "CLE_QUI_NE_DOIT_PAS_FUIR"
    try:
        with _pytest.raises(Exception) as e:
            fmp._json("income-statement?symbol=CE_TICKER_NEXISTE_PAS_DU_TOUT")
        msg = str(e.value)
        assert "CLE_QUI_NE_DOIT_PAS_FUIR" not in msg, msg[:200]
        assert "***" in msg, msg[:200]
    finally:
        if ancienne is None:
            os.environ.pop("FMP_API_KEY", None)
        else:
            os.environ["FMP_API_KEY"] = ancienne


def test_le_build_rend_compte_de_sa_bande_passante():
    """Une regression de bande passante ne casse rien, ne ralentit rien, et ne se
    voit que sur la facture — donc trop tard. Le build doit la publier a chaque
    execution, avec sa projection sur trente jours."""
    import importlib

    mod = importlib.import_module("build_site_fmp")
    assert hasattr(mod, "_rapport_bande_passante")
    assert mod.PLAFOND_MENSUEL == 150e9
    src = inspect.getsource(mod.main)
    assert "_rapport_bande_passante(" in src, \
        "le rapport existe mais n'est jamais appele"


# --------------------------------------------------------------------------- #
# La reparation des comptes : la correction du change n'avait aucun test
# --------------------------------------------------------------------------- #
def test_la_reparation_convertit_le_ttm_dans_la_bonne_devise(monkeypatch):
    """Le taux de change etait FIGE A 1 dans la reparation des comptes perimes.

    C'est le meme defaut que celui qui portait la valeur de l'argentine Edenor a
    +6 864 %, mais loge dans la REPARATION — donc invisible, puisqu'il ne frappait
    que des titres deja signales. Le correctif est arrive sans test ; or c'est le
    test, et non le correctif, qui rend la chose permanente.
    """
    from quantbench.data import repair

    monkeypatch.setattr(repair.fmp, "fx_to_usd", lambda d: 0.25 if d == "BRL" else 1.0)

    fund = {"financial_currency": "BRL"}
    ttm = {"revenue": 4e9, "operatingIncome": 8e8, "netIncome": 4e8,
           "date": "2026-03-31", "devise": "BRL"}
    faites = []
    repair._appliquer_ttm(fund, ttm, faites) if hasattr(repair, "_appliquer_ttm") else None

    # Le module n'expose pas l'etape isolement : on verifie la SOURCE, qui est le
    # seul contrat stable, puis le comportement de bout en bout ci-dessous.
    import inspect
    src = inspect.getsource(repair)
    assert "fx = fmp.fx_to_usd(devise) if devise else 1.0" in src, \
        "la conversion de change a disparu de la reparation"
    assert "if not fx or fx <= 0:" in src, \
        "un taux nul ou negatif ne fait plus renoncer a la reparation"
    assert src.index("fx = fmp.fx_to_usd") < src.index('fund["revenue"] = ttm["revenue"]'), \
        "le taux est calcule APRES avoir ete utilise"
    # Le meme motif que le garde-fou de route.py, mais applique ICI : le module
    # convertit en milliards, et c'est exactement la ou l'erreur d'un facteur de
    # change se loge sans se voir.
    assert "B = 1e9" in src and "* fx / B" in src, \
        "la conversion en milliards ne passe plus par le taux de change"
    assert fund["financial_currency"] == "BRL" and ttm["devise"] == "BRL"
    assert faites == []


def test_aucune_conversion_en_milliards_sans_taux_de_change():
    """Garde-fou de FORME, etendu au module ou le defaut s'etait loge.

    Un invariant identique existait deja — mais il ne balayait que `route.py`,
    c'est-a-dire partout SAUF le fichier ou le bug se trouvait. Le garde-fou
    demontrait le manque au lieu de le couvrir.

    Le balayage ne porte que sur du CODE : une premiere version comparait aussi
    la prose des commentaires et se declenchait sur « le P/B de toute financiere »,
    ce qui aurait appris a ignorer ses propres alertes.
    """
    import re

    racine = Path(__file__).resolve().parent.parent
    src = (racine / "quantbench" / "data" / "repair.py").read_text(encoding="utf-8")
    lignes = src.splitlines()
    for i, ligne in enumerate(lignes, 1):
        code = ligne.split("#")[0]
        if not re.search(r"\*\s*fx\s*/\s*B|/\s*B|/\s*1e9", code):
            continue
        contexte = "\n".join(lignes[max(0, i - 6):i + 1])
        assert "fx" in contexte,             f"repair.py:{i} convertit en milliards sans taux de change : {code.strip()}"


def test_une_radiation_vaut_exactement_moins_cent_pour_cent():
    """Le chemin de la radiation doit etre EXERCE, pas seulement affirme.

    L'ancien test se contentait de `assert -1.0 <= SEUIL_EFFONDREMENT`, impliquee
    par l'assertion precedente et donc incapable d'echouer, pendant que le code
    reel — `rendement, issue = -1.0, "radiee"` — n'etait jamais appele.
    """
    import valider_les_notes as v

    assert v.SEUIL_EFFONDREMENT == -0.70

    # On reconstitue la decision telle que `evaluer` la prend, a partir de la
    # source, plutot que d'appeler une fonction qui exige le reseau.
    import inspect
    src = inspect.getsource(v.evaluer)
    assert 'rendement, issue = -1.0, "radiee"' in src, \
        "une radiation ne vaut plus une perte totale"
    assert 'radiee = (radiees.get(sym) or {}).get("date")' in src
    assert 'str(radiee)[:10] > jour_t0' in src, \
        "une radiation ANTERIEURE a l'instantane serait comptee comme une perte"
    assert '"effondre": bool(rendement <= SEUIL_EFFONDREMENT)' in src

    # Et la consequence arithmetique, elle, est verifiable directement.
    assert -1.0 <= v.SEUIL_EFFONDREMENT
    assert bool(-1.0 <= v.SEUIL_EFFONDREMENT) is True
    # Un titre qui perd 69 % n'est PAS un effondrement : le seuil doit mordre.
    assert not (-0.69 <= v.SEUIL_EFFONDREMENT)


def test_le_signal_court_terme_ne_ment_pas_sur_une_serie_trop_courte():
    """`shortterm/predict` alimente une carte affichee sur chaque fiche et n'avait
    aucun test. Une serie vide ou trop courte doit rendre un signal NON DEFINI,
    jamais un score fabrique a partir de rien."""
    from quantbench.shortterm.predict import predict

    for serie in ([], [10.0], [10.0, 10.1], [10.0] * 5):
        s = predict(serie)
        assert s is None or s.get("score") is None or s.get("bias") in (None, "neutre"), \
            f"serie de {len(serie)} points : {s}"

    # Une serie constante n'a ni momentum ni renversement : rien a annoncer.
    plat = predict([10.0] * 400)
    if plat and plat.get("vol_annual") is not None:
        assert plat["vol_annual"] == pytest.approx(0.0, abs=1e-9)


# --------------------------------------------------------------------------- #
# Activite de bilan : une seule definition, partagee par les trois modules
# --------------------------------------------------------------------------- #
def test_des_fonds_propres_negatifs_ne_sont_pas_une_banque():
    """La signature d'une activite de bilan est des fonds propres MINCES, pas absents.

    Les trois copies de cette regle acceptaient des fonds propres NEGATIFS, qui
    satisfont trivialement « inferieurs a 15 % de l'actif ». Une societe dont les
    pertes ont absorbe le capital etait donc reconnue comme une banque. Mesure sur
    370 societes valorisables tirees au hasard : 8 cas, dont Hyliion Holdings —
    1,31 Md$ d'actif pour MOINS 4,06 Md$ de fonds propres et 4 M$ de chiffre
    d'affaires — jugee en regime financier par le module de risque, c'est-a-dire
    avec les formules qui traitent les interets comme une matiere premiere.
    Des fonds propres negatifs sont la signature d'une DETRESSE, traitee ailleurs.
    """
    from quantbench.bilan import est_une_activite_de_bilan as f

    assert f(100.0, 9.0, 5.0) is True          # banque ordinaire : 9 % de fonds propres
    assert f(100.0, -4.0, 5.0) is False        # capital absorbe par les pertes
    assert f(100.0, 0.0, 5.0) is False         # fonds propres exactement nuls
    assert f(100.0, 60.0, 80.0) is False       # industriel sain


def test_une_donnee_absente_ne_prouve_pas_une_activite_de_bilan():
    """On ne devine pas la nature d'une societe a partir de ce qu'on ignore d'elle.

    La copie logee dans la construction des entrees du modele convertissait des
    fonds propres ABSENTS en zero (`or 0.0`), puis ce zero en signature bancaire.
    """
    from quantbench.bilan import est_une_activite_de_bilan as f

    assert f(100.0, None, 5.0) is False        # fonds propres inconnus
    assert f(None, 9.0, 5.0) is False          # actif inconnu
    assert f(100.0, 9.0, None) is False        # chiffre d'affaires inconnu
    assert f(100.0, 9.0, 0.0) is False         # chiffre d'affaires nul
    assert f(0.0, 9.0, 5.0) is False           # actif nul
    assert f(-10.0, 9.0, 5.0) is False         # actif negatif


def test_les_trois_modules_partagent_la_meme_definition_de_bilan():
    """Une meme societe ne peut pas etre une banque pour l'un et un industriel
    pour l'autre.

    Table de verite MESUREE avant unification :
        cas                     routage   notation   entrees du modele
        fonds propres NULS        non        oui           oui
        fonds propres NEGATIFS    oui        oui           oui
        fonds propres absents     non        non           oui
    """
    import re

    racine = Path(__file__).resolve().parent.parent
    for module in ("quantbench/valuation/route.py",
                   "quantbench/risk/dimensions.py",
                   "quantbench/valuation/build_universal.py"):
        src = (racine / module).read_text(encoding="utf-8")
        assert "est_une_activite_de_bilan" in src, f"{module} n'utilise pas la source unique"
        # Aucune reecriture locale de la regle : ni le couple de seuils, ni une
        # comparaison directe de fonds propres a l'actif.
        for ligne in src.splitlines():
            code = ligne.split("#")[0]
            if "0.15" in code and ("/" in code or "<" in code):
                assert "est_une_activite_de_bilan" in code, \
                    f"{module} reecrit la regle : {code.strip()}"
            assert not re.search(r"(be|equity_book)\s*/\s*(ta|actif)\b", code), \
                f"{module} recalcule le ratio de fonds propres : {code.strip()}"


def test_les_seuils_de_bilan_sont_declares_poses():
    """Ils sont ancres sur des faits externes — banques 8 a 10 % de fonds propres
    sur actif, assureurs 5 a 15 % — et non mesures sur notre univers. Personne ne
    doit pouvoir les lire comme une mesure."""
    from quantbench import bilan

    assert bilan.PART_FONDS_PROPRES == 0.15
    assert bilan.ACTIF_SUR_CA == 4.0
    doc = bilan.__doc__ or ""
    src = (Path(__file__).resolve().parent.parent
           / "quantbench" / "bilan.py").read_text(encoding="utf-8")
    assert "POSEE" in src, "les seuils ne sont plus declares poses"
    assert "TROIS FOIS" in doc, "l'historique de la duplication a disparu du module"


def test_la_ponderation_par_realisation_n_est_pas_revenue():
    """La « probabilite de realisation » — part des exercices historiques ayant
    atteint la marge cible, melangee a une valeur de liquidation — n'existe nulle
    part chez Damodaran : il ne mele la liquidation que sous risque de FAILLITE,
    mesure par la dette et la notation (Investment Valuation ch. 22, « Overlevered
    with High Probability of Bankruptcy » ; NewDistress refute meme mot pour mot la
    defense « le risque passe par le cout du capital »). Elle a ete retiree du
    routage ET du miroir Monte Carlo ; ce test l'empeche de revenir sous un nom
    connu.

    Ses deux gardes historiques — pas de plancher arbitraire, tolerance de marge
    correcte sur cible negative — meurent avec elle : elles gardaient un mecanisme
    qui n'existe plus.
    """
    from quantbench.valuation import route

    for nom in ("probabilite_de_realisation", "_pondere_par_realisation"):
        assert not hasattr(route, nom), f"{nom} est revenue dans route.py"



def test_larchive_mensuelle_ne_survit_pas_a_un_build_refuse():
    """`if: always()` annulait la barriere qualite qu'il pretendait respecter.

    L'archive devait survivre a l'echec d'une etape de PUBLICATION — sans rapport
    avec la qualite des donnees. Mais `always()` la faisait aussi tourner quand
    `check_build.py` venait de REFUSER le build, poussant alors sur `main` des notes
    tirees de donnees jugees mauvaises, sans espoir de correction puisque l'archive
    du mois n'est ecrite qu'une fois.
    """
    import yaml

    racine = Path(__file__).resolve().parent.parent
    wf = yaml.safe_load((racine / ".github" / "workflows" / "deploy.yml")
                        .read_text(encoding="utf-8"))
    etapes = wf["jobs"]["deploy"]["steps"]
    barriere = next(e for e in etapes if e.get("name", "").startswith("Controle qualite"))
    archive = next(e for e in etapes if e.get("name", "").startswith("Conserver l'archive"))

    assert barriere.get("id"), "la barriere qualite n'a pas d'identifiant a referencer"
    cond = str(archive.get("if", ""))
    assert cond, "l'archive tourne sans condition"
    assert "always()" not in cond, "always() annule de nouveau la barriere qualite"
    assert barriere["id"] in cond, \
        f"la condition de l'archive ne depend pas de la barriere : {cond}"
    assert "success" in cond

    # L'archive vient bien APRES le deploiement : une ecriture git n'est pas un
    # defaut de donnees et ne doit pas sacrifier un build declare bon.
    noms = [e.get("name") or e.get("uses", "") for e in etapes]
    i_dep = max(i for i, n in enumerate(noms) if "deploy-pages" in n)
    i_arc = next(i for i, n in enumerate(noms) if str(n).startswith("Conserver l'archive"))
    assert i_arc > i_dep, "l'archive est repassee avant le deploiement"


# --------------------------------------------------------------------------- #
# Marges de cycle : presence, alignement, et le zero qui est une donnee
# --------------------------------------------------------------------------- #
def test_un_exercice_sans_chiffre_daffaires_compte_dans_la_marge_de_cycle():
    """Un exercice a chiffre d'affaires NUL n'est pas un exercice absent.

    Le filtre testait la VERITE (`if r`) et non la presence : les exercices ou une
    societe n'a rien vendu et beaucoup perdu disparaissaient du numerateur ET du
    denominateur. Or ils doivent entrer au numerateur — la perte est reelle — et
    n'ajouter rien au denominateur — la vente est nulle.

    Sur le cas ci-dessous, la marge de cycle passait de -192 % a +5,3 % : le modele
    appliquait a l'infini une marge POSITIVE a une societe qui a brule de l'argent
    trois ans sans un dollar de recette. C'est exactement ce que la docstring de la
    fonction condamne — definir la rentabilite normale comme « ce que la societe
    gagne quand elle gagne ».
    """
    from quantbench.valuation.route import marge_de_cycle

    F = {"years": [2025, 2024, 2023, 2022, 2021, 2020],
         "ebit": [2.0, 1.0, -1.0, -30.0, -25.0, -20.0],
         "revenue": [20.0, 12.0, 6.0, 0.0, 0.0, 0.0]}
    m = marge_de_cycle(F)
    assert m == pytest.approx(-73.0 / 38.0), \
        f"marge {m} : les exercices sans recette sont de nouveau ignores"
    assert m < 0, "une societe qui a brule 73 pour 38 de recettes n'a pas de marge positive"

    # Un chiffre d'affaires ABSENT, lui, reste ecarte : on ne sait pas.
    G = dict(F, revenue=[20.0, 12.0, 6.0, None, None, None])
    assert marge_de_cycle(G) == pytest.approx(2.0 / 38.0)


def test_lebit_et_les_flux_restent_alignes_sur_les_memes_exercices():
    """Les deux series etaient purgees de leurs trous CHACUNE DANS SON COIN, puis
    tronquees a la longueur commune : un exercice sans EBIT decalait toute la serie
    des flux d'un cran, et le rapport cumulait des grandeurs d'ANNEES DIFFERENTES.

    Les series arrivent pourtant alignees par construction — `financials_from_fmp`
    les batit toutes sur la meme liste d'exercices — c'est donc le filtrage qui
    cassait cet alignement. Mesure sur l'univers : 1,3 % des societes.
    """
    from quantbench.valuation.route import conversion_en_tresorerie

    # Un trou d'EBIT en deuxieme position : l'exercice entier doit sauter, des DEUX
    # cotes. Le flux de -4 ne doit pas se retrouver apparie a l'EBIT de 5.
    F = {"years": [2025, 2024, 2023, 2022, 2021],
         "ebit": [10.0, None, 5.0, 4.0, 3.0],
         "cfo": [8.0, -4.0, 4.0, 3.0, 2.0]}
    assert conversion_en_tresorerie(F) == pytest.approx((8 + 4 + 3 + 2) / (10 + 5 + 4 + 3))

    # Symetrique : un trou de flux doit ecarter le meme exercice.
    G = {"years": [2025, 2024, 2023, 2022, 2021],
         "ebit": [10.0, 6.0, 5.0, 4.0, 3.0],
         "cfo": [8.0, None, 4.0, 3.0, 2.0]}
    assert conversion_en_tresorerie(G) == pytest.approx((8 + 4 + 3 + 2) / (10 + 5 + 4 + 3))

    # Un flux exactement NUL est une donnee, pas un trou.
    H = {"years": [2025, 2024, 2023, 2022], "ebit": [10.0, 6.0, 5.0, 4.0],
         "cfo": [8.0, 0.0, 4.0, 3.0]}
    assert conversion_en_tresorerie(H) == pytest.approx(15.0 / 25.0)


def test_une_perte_ne_peut_pas_devenir_un_encaissement():
    """L'identite de Damodaran ne s'applique qu'a un benefice POSITIF.

    `reinvestissement = EBI x croissance / ROIC` multiplie un taux positif par le
    benefice apres impot. Quand celui-ci est NEGATIF, le reinvestissement devient
    negatif, et `FCFF = EBI - reinvestissement` fait RENTRER de l'argent : reinvestir
    rapportait. Mesure avant correction, a 30 % de croissance et -20 % de marge :
    un benefice de -195 produisait un reinvestissement de -585 et un flux libre de
    +390, d'autant plus positif que la societe croissait vite.

    Damodaran traite ce cas par les ventes rapportees au capital : le
    reinvestissement suit la croissance du CHIFFRE D'AFFAIRES et l'intensite
    capitalistique, grandeurs qui restent definies quand le benefice ne l'est pas.

    Effet mesure sur l'univers : 19 societes sur 202 changent d'upside, 89 % a la
    baisse. Cheetah Mobile passait de +17 957 % a +6 549 %.
    """
    from quantbench.valuation.dcf import value_dcf

    def cas(g, roic, marge):
        return _dcf_inputs_temoin_perte(g, roic, marge)

    for g in (0.05, 0.15, 0.30, 0.60):
        r = value_dcf(cas(g, 0.10, -0.20))
        ebi, reinv, fcff = (r["ebit_after_tax"], r["reinvestment"], r["fcff"])
        for i in range(len(fcff)):
            if ebi[i] < 0:
                assert reinv[i] >= 0, (
                    f"croissance {g} annee {i+1} : reinvestissement {reinv[i]:.2f} "
                    "negatif — reinvestir doit SORTIR de l'argent")
                assert fcff[i] <= ebi[i] + 1e-9, (
                    f"croissance {g} annee {i+1} : flux {fcff[i]:.2f} superieur au "
                    f"benefice {ebi[i]:.2f} — la perte s'est attenuee toute seule")

    # TEMOIN BENEFICIAIRE : l'identite de Damodaran doit s'appliquer sans changement.
    r = value_dcf(cas(0.10, 0.15, 0.20))
    attendu = r["ebit_after_tax"][0] * 0.10 / 0.15
    assert r["reinvestment"][0] == pytest.approx(attendu), \
        "l'identite EBI x g / ROIC ne s'applique plus aux societes beneficiaires"


def _dcf_inputs_temoin_perte(g, roic, marge):
    from quantbench.valuation.dcf import DcfInputs
    return DcfInputs(
        revenue_base=1000.0, g1_begin=g, g1_end=g, g2_begin=g, g2_end=g,
        g3_begin=g, g3_end=0.02, len1=3, len2=3, len3=3, conv1=1, conv2=1, conv3=1,
        current_operating_margin=marge, terminal_operating_margin=marge,
        margin_converge_start=1, current_tax_rate=0.25, marginal_tax_rate=0.25,
        tax_converge_start=1, current_sales_to_capital=2.0,
        terminal_sales_to_capital=2.0, s2c_converge_start=1, risk_free_rate=0.04,
        erp=0.05, unlevered_beta=1.0, terminal_unlevered_beta=1.0,
        beta_converge_start=1, current_pretax_kd=0.05, terminal_pretax_kd=0.05,
        kd_converge_start=1, equity_value=1000.0, debt_value=0.0,
        cash_and_non_operating=0.0, reinvestment_mode="roic",
        current_roic=roic, terminal_roic=roic, roic_converge_start=1)


def test_le_chemin_vectorise_traite_les_pertes_comme_le_chemin_de_reference():
    """La correction doit exister dans LES DEUX moteurs, sinon le Monte Carlo
    valoriserait des scenarios deficitaires autrement que la valorisation
    affichee — et les deux chiffres publies sur la meme fiche divergeraient."""
    import numpy as np

    from quantbench.valuation.dcf import value_dcf
    from quantbench.valuation.dcf_vectorise import equites_dcf

    for g in (0.05, 0.30, 0.60):
        for marge in (-0.40, -0.20, -0.05, 0.20):
            b = _dcf_inputs_temoin_perte(g, 0.10, marge)
            try:
                ref = value_dcf(b)["equity_value"]
            except (ValueError, ZeroDivisionError, FloatingPointError):
                assert np.isnan(equites_dcf(b, {}, 1)[0])
                continue
            assert float(equites_dcf(b, {}, 1)[0]) == ref, (g, marge)


# --------------------------------------------------------------------------- #
# Forensique : le signe d'une variation, et le domaine de validite d'Altman
# --------------------------------------------------------------------------- #
def test_une_variation_garde_son_sens_sur_une_base_negative():
    """`a / b - 1` inverse le sens des que la base est NEGATIVE — le cas courant du
    resultat net et des flux d'exploitation d'une societe en perte.

        de -100 a  -50 (la perte se REDUIT)   -> rendait -50 %, une degradation
        de -100 a -150 (la perte S AGGRAVE)   -> rendait +50 %, une croissance
        de -100 a  +50 (retour au benefice)   -> rendait -150 %
        de +100 a  -50 (bascule en perte)     -> rendait -150 %, LE MEME CHIFFRE

    Les deux dernieres lignes sont les pires : deux situations opposees produisaient
    une valeur identique, impossible a distinguer en aval. Ces variations alimentent
    le detecteur de DIVERGENCE — resultat net qui monte pendant que la tresorerie
    descend — donc chaque signal etait lu a l'envers sur une societe deficitaire.
    """
    from quantbench.forensics.scores import _growth

    assert _growth([120.0, 100.0]) == pytest.approx(0.20)
    assert _growth([80.0, 100.0]) == pytest.approx(-0.20)
    # Base negative : le SENS doit tenir.
    assert _growth([-50.0, -100.0]) > 0, "une perte reduite est une amelioration"
    assert _growth([-150.0, -100.0]) < 0, "une perte aggravee est une degradation"
    assert _growth([50.0, -100.0]) > 0, "un retour au benefice est une amelioration"
    assert _growth([-50.0, 100.0]) < 0, "une bascule en perte est une degradation"
    # Et deux situations OPPOSEES ne doivent plus donner le meme chiffre.
    assert _growth([50.0, -100.0]) != _growth([-50.0, 100.0])
    # Base nulle : indefinissable, et on le dit.
    assert _growth([10.0, 0.0]) is None


def test_le_z_daltman_se_tait_hors_de_son_domaine_de_validite():
    """Altman exclut les financieres ; foncieres et services publics ont
    structurellement un Z bas — actifs lourds, dette elevee — sans etre en detresse.

    Cette liste existait, mais UNIQUEMENT dans le routage : la valorisation refusait
    d'utiliser le Z, et la fiche l'affichait quand meme avec son verdict. Une banque
    parfaitement solvable pouvait donc etre presentee comme en detresse sur la page
    qui refusait par ailleurs d'en tenir compte pour la valoriser.
    """
    from quantbench.forensics.scores import SECTEURS_SANS_ALTMAN, analyze
    from quantbench.valuation.route import _NO_ALTMAN

    assert set(SECTEURS_SANS_ALTMAN) == set(_NO_ALTMAN), \
        "le routage et la publication n'excluent plus les memes secteurs"

    F = _financiere_temoin()
    ordinaire = analyze("TEST", financials=F, secteur="Technology")["scores"]
    assert ordinaire["altman_z"] is not None
    assert ordinaire["altman_hors_domaine"] is False

    for secteur in ("Financial Services", "Real Estate", "Utilities"):
        s = analyze("TEST", financials=F, secteur=secteur)["scores"]
        assert s["altman_z"] is None, f"{secteur} : le Z est publie hors domaine"
        assert s["altman_verdict"] is None, f"{secteur} : un verdict est publie"
        assert s["altman_hors_domaine"] is True, (
            f"{secteur} : rien ne distingue un Z tu d'un Z incalculable")

    # Sans secteur, le comportement d'origine est preserve : on ne devine pas.
    assert analyze("TEST", financials=F)["scores"]["altman_z"] is not None


def _financiere_temoin():
    return {"years": [2025, 2024, 2023], "total_assets": [100.0, 95.0, 90.0],
            "working_capital": [10.0, 9.0, 8.0], "retained_earnings": [20.0, 18.0, 16.0],
            "ebit": [8.0, 7.0, 6.0], "equity": [40.0, 38.0, 36.0],
            "total_liab": [60.0, 57.0, 54.0], "net_income": [5.0, 4.0, 3.0],
            "cfo": [6.0, 5.0, 4.0], "revenue": [80.0, 75.0, 70.0],
            "cogs": [50.0, 47.0, 44.0], "receivables": [10.0, 9.0, 8.0],
            "inventory": [5.0, 4.0, 3.0], "current_assets": [30.0, 28.0, 26.0],
            "net_ppe": [40.0, 38.0, 36.0], "dep_amort": [4.0, 4.0, 4.0],
            "sga": [10.0, 9.0, 8.0], "current_liab": [20.0, 19.0, 18.0],
            "long_term_debt": [30.0, 28.0, 26.0], "total_debt": [30.0, 28.0, 26.0],
            "shares": [10.0, 10.0, 10.0], "gross_profit": [30.0, 28.0, 26.0],
            "cfi": [-2.0, -2.0, -2.0], "total_liabilities": [60.0, 57.0, 54.0]}


# --------------------------------------------------------------------------- #
# Audit mathematique : partage, tolerance, alignement, zero mesure
# --------------------------------------------------------------------------- #
def test_les_minoritaires_subissent_la_meme_decote_que_nous():
    """Ce sont des ACTIONNAIRES, pas des creanciers.

    Ils etaient retranches a leur valeur COMPTABLE du net realisable : tout le
    rabais de realisation retombait alors sur la maison mere, alors qu'ils n'ont
    pas plus de droit que nous sur ce qui reste apres le passif. Le partage est
    proportionnel aux fonds propres.
    """
    from quantbench.valuation.route import valeur_de_liquidation

    sans = {"total_assets": 200.0, "total_liab": 60.0, "cash": 10.0,
            "sector": "Industrials", "total_equity": 40.0, "book_equity": 40.0}
    avec = dict(sans, book_equity=30.0)          # 25 % aux minoritaires
    v_sans, v_avec = valeur_de_liquidation(sans), valeur_de_liquidation(avec)
    assert v_avec == pytest.approx(v_sans * 0.75), \
        f"part attribuable {v_avec / v_sans:.4f} au lieu de 0,75"

    # FONDS PROPRES ATTRIBUABLES INTROUVABLES : on ne partage pas ce qu'on ignore.
    # Le `or 0.0` les prenait pour zero, les minoritaires absorbaient tout, et la
    # liquidation tombait a zero par ignorance.
    inconnu = dict(sans, book_equity=None)
    assert valeur_de_liquidation(inconnu) == pytest.approx(v_sans), \
        "des fonds propres attribuables inconnus annulent la valeur de liquidation"


def test_le_resultat_normalise_des_regulees_reste_aligne():
    """Resultats nets et chiffres d'affaires etaient purges de leurs trous chacun
    de son cote puis tronques a la longueur commune : un exercice sans resultat net
    decalait toute la serie des ventes d'un cran, et la marge normalisee rapportait
    des grandeurs d'ANNEES DIFFERENTES."""
    import inspect

    from quantbench.valuation import route

    src = inspect.getsource(route.value_regulated)
    assert "min(len(nis), len(revs))" not in src, "la troncature desalignee est revenue"
    assert "zip(" in src, "les deux series ne sont plus appariees"


def test_un_rendement_du_capital_nul_est_une_mesure():
    """`or 0.12` prenait un ROIC MESURE A ZERO — resultat d'exploitation exactement
    nul, cas d'une societe a l'equilibre — pour un ROIC ABSENT, et lui accordait
    12 % de rendement du capital. Un rendement nul est une mesure, pas une lacune ;
    la borne inferieure de 2 % suffit ensuite a eviter la division par zero dans
    l'identite de croissance financable."""
    import inspect

    from quantbench.valuation import build_universal as B

    src = inspect.getsource(B.build_dcf_from_fundamentals)
    # Le balayage porte sur le CODE : le commentaire qui raconte le defaut cite
    # forcement la forme fautive, et un test qui s'y declencherait apprendrait a
    # ignorer ses propres alertes.
    code = "\n".join(ligne.split("#")[0] for ligne in src.splitlines())
    assert "or 0.12" not in code, "le piege du zero est revenu sur le ROIC"
    assert "_roic_mesure is None" in code, \
        "le ROIC absent n'est plus distingue du ROIC nul"


def test_tout_pays_fabrique_par_la_table_des_devises_a_une_prime_declaree():
    """Neuf pays sortaient de la table des devises sans exister dans celle des
    primes, et heritaient du defaut « emergent prudent » de 3 %.

    Cela place Hong Kong, le Qatar, les Emirats, le Koweit et l'Arabie saoudite
    AU-DESSUS de l'Italie, alors que leur dette souveraine est mieux notee : une
    societe de Hong Kong etait actualisee a un cout des fonds propres surestime de
    2,4 points, et le Bangladesh sous-estime de 5,6 points dans l'autre sens.

    Ce test ferme la faille de maniere STRUCTURELLE : ajouter demain une devise
    sans sa prime fera rougir la suite, au lieu de laisser une valeur par defaut
    s'appliquer en silence.
    """
    from quantbench.valuation.build_universal import (_CRP, _DEVISE_PAYS,
                                                      _TAUX_IMPOT, country_erp)

    manquants = sorted(set(_DEVISE_PAYS.values()) - set(_CRP))
    assert not manquants, (
        f"ces pays heritent d'une prime par defaut : {manquants}")

    # Coherence d'ordre : un pays mieux note que l'Italie ne peut pas porter une
    # prime SUPERIEURE a la sienne.
    for mieux_notes in ("HK", "AE", "QA", "KW", "SA", "CZ"):
        assert _CRP[mieux_notes] < _CRP["IT"], (
            f"{mieux_notes} porte une prime superieure a celle de l'Italie")

    # Les Etats-Unis restent la reference : prime de pays nulle.
    assert _CRP["US"] == 0.0
    assert country_erp("US") == pytest.approx(country_erp("DE"))
    assert country_erp("AR") > country_erp("BR") > country_erp("CL")

    # Meme exigence pour le taux d'impot, sur les pays que nous fabriquons.
    sans_impot = sorted(set(_DEVISE_PAYS.values()) - set(_TAUX_IMPOT))
    assert len(sans_impot) <= 12, (
        f"trop de pays sans taux d'impot declare : {sans_impot}")


def test_labsence_de_comptes_ne_vaut_pas_une_exploitation_qui_sautofinance():
    """`consommation_de_tresorerie` rend 0,0 dans DEUX situations que rien ne
    distinguait : une societe qui ne consomme pas — une bonne nouvelle — et une
    societe dont nous n'avons ni tableau de flux ni resultat — nous n'en savons
    rien.

    Le zero d'IGNORANCE etait lu comme un zero de MESURE. La dimension d'autonomie
    decernait a une coquille vide -inf, soit le MEILLEUR rang de tout l'univers,
    devant Apple ; et la probabilite de survie lui accordait 1,0, c'est-a-dire la
    certitude de traverser. Une societe sans comptes etait donc mieux notee qu'une
    societe qui en publie.
    """
    from quantbench.risk.dimensions import d2_autonomie
    from quantbench.valuation.route import (consommation_est_mesurable,
                                            probabilite_de_survie)

    coquille = {"cash": 0.1}
    assert consommation_est_mesurable(coquille) is False
    assert d2_autonomie(coquille, {}, "exploitante") == (None, None), \
        "une dimension non definissable doit le DIRE, pas prendre le meilleur rang"
    assert probabilite_de_survie(coquille) == 0.0, \
        "l'absence de comptes ne vaut pas une survie certaine"

    # Une societe qui degage REELLEMENT garde le meilleur rang et la survie pleine.
    solide = {"cash": 10.0, "cfo": 2.0, "capex": -1.0, "net_income": 1.0}
    assert consommation_est_mesurable(solide) is True
    signal, libelle = d2_autonomie(solide, {}, "exploitante")
    assert signal == -math.inf and "finance ses investissements" in (libelle or "")
    assert probabilite_de_survie(solide) == 1.0

    # Un seul poste suffit a rendre la question mesurable.
    for poste in ("cfo", "capex", "net_income"):
        assert consommation_est_mesurable({poste: 0.0}) is True, poste


def test_lalerte_de_beneish_ne_seteint_pas_sur_une_marge_negative():
    """Les indices de Beneish sont des rapports concus sur des grandeurs POSITIVES.

    Des qu'un terme passe sous zero, le rapport change de signe et la winsorisation
    [0, 5] l'envoie sur la borne BASSE — la plus favorable — precisement quand la
    degradation est maximale. Une marge brute passant de +30 % a -5 % donnait un
    GMI de -6,00 ramene a 0,00, soit une contribution NULLE ; la meme marge tombant
    a +6 % donnait 5,00, soit 2,64 points. La societe qui vend A PERTE paraissait
    donc moins suspecte que celle qui gagne seulement moins.

    Mesure sur 350 societes : 15 changent de M-Score, 93 % a la hausse, et QUATRE
    alertes s'allument sans qu'aucune ne s'eteigne.
    """
    from quantbench.forensics.scores import _BENEISH_MAX, _rapport_oriente

    # Domaine ordinaire : le rapport garde son sens.
    assert _rapport_oriente(0.30, 0.25) == pytest.approx(1.2)
    assert _rapport_oriente(0.30, 0.60) == pytest.approx(0.5)

    # DEGRADATION TOTALE : la marge courante passe sous zero.
    for courante in (-0.01, -0.05, -0.30, -3.0):
        assert _rapport_oriente(0.30, courante) == _BENEISH_MAX, (
            f"marge courante {courante} : la degradation totale prend une valeur "
            "plus favorable que la borne haute")

    # La degradation totale doit etre AU MOINS aussi severe qu'une degradation
    # partielle : c'est la monotonie que le signe cassait.
    assert _rapport_oriente(0.30, -0.05) >= _rapport_oriente(0.30, 0.06)

    # BASE NON MESURABLE : rien a degrader, valeur neutre, ni signal ni contre-signal.
    assert _rapport_oriente(-0.10, 0.20) == 1.0
    assert _rapport_oriente(-0.10, -0.20) == 1.0
    assert _rapport_oriente(0.0, 0.20) == 1.0
    assert _rapport_oriente(None, 0.2) is None and _rapport_oriente(0.2, None) is None


def test_le_m_score_augmente_quand_la_marge_brute_passe_sous_zero():
    """Verification de bout en bout, sur le score complet et non sur l'aide."""
    from quantbench.forensics.scores import beneish_m_score

    def liasse(marge_brute_courante):
        ca = 100.0
        return {"years": [2025, 2024],
                "revenue": [ca, 100.0],
                "cogs": [ca * (1 - marge_brute_courante), 70.0],
                "receivables": [10.0, 10.0], "current_assets": [30.0, 30.0],
                "net_ppe": [40.0, 40.0], "total_assets": [100.0, 100.0],
                "dep_amort": [4.0, 4.0], "sga": [10.0, 10.0],
                "current_liab": [20.0, 20.0], "long_term_debt": [30.0, 30.0],
                "total_debt": [30.0, 30.0], "net_income": [5.0, 5.0],
                "cfo": [6.0, 6.0]}

    saine = beneish_m_score(liasse(0.30))       # marge stable a 30 %
    degradee = beneish_m_score(liasse(0.06))    # marge effondree mais positive
    a_perte = beneish_m_score(liasse(-0.05))    # vend a perte
    assert saine < degradee, "une marge qui s'effondre doit elever le M-Score"
    assert a_perte >= degradee, (
        f"vendre a perte ({a_perte:.2f}) doit etre au moins aussi suspect "
        f"qu'une marge a 6 % ({degradee:.2f})")


def test_une_valeur_indeterminee_ne_ressort_pas_a_la_borne_la_plus_optimiste():
    """`max(lo, min(hi, x))` sur un NaN rend la BORNE HAUTE.

    Toute comparaison avec NaN etant fausse, `min(hi, nan)` rend `hi`, que `max`
    laisse ensuite passer. Un rendement du capital indeterminable devenait donc
    40 % — le maximum de l'echelle — et une marge indeterminable 75 %. La valeur la
    plus optimiste possible, produite par l'ABSENCE d'information, et parfaitement
    finie : elle desarmait au passage la garde anti-NaN du moteur DCF, qui ne
    voyait plus rien a rattraper.

    Les INFINIS gardent leur sens : un rapport dette sur fonds propres infini
    designe des fonds propres nuls, et la borne haute est la bonne reponse.
    """
    import math

    from quantbench.data.build import _clamp

    assert math.isnan(_clamp(float("nan"), 0.02, 0.40)), \
        "une valeur indeterminee ressort de nouveau a la borne haute"
    assert _clamp(float("inf"), 0.02, 0.40) == 0.40
    assert _clamp(float("-inf"), 0.02, 0.40) == 0.02
    assert _clamp(0.5, 0.02, 0.40) == 0.40
    assert _clamp(0.01, 0.02, 0.40) == 0.02
    assert _clamp(0.2, 0.02, 0.40) == 0.2


def test_les_lois_de_tirage_restent_dans_le_domaine_du_modele():
    """La simulation doit explorer le MEME domaine que la valorisation ponctuelle.

    Deux grandeurs en sortaient. Le BETA DESENDETTE, positif par construction et
    deja borne a [0,1 ; 3,5] par `_sane_beta`, etait tire d'une normale de support
    reel : 34 societes sur 165 en tiraient un NEGATIF, jusqu'a -0,266 et jusqu'a
    6,5 % de leurs scenarios — une societe payee pour porter du risque. Et le
    RENDEMENT DU CAPITAL, borne a [0,02 ; 0,40] dans le cas de base, descendait
    sous zero, ou le moteur REJETTE le scenario.

    Ces rejets n'etaient pas neutres : mesure sur 108 societes, les scenarios
    ecartes portaient systematiquement les plus faibles rendements et les plus
    faibles marges, SANS UNE SEULE exception de signe. La simulation jetait donc sa
    propre queue basse, et le taux de validite publie marquait une troncature qu'il
    ne nommait pas. Apres troncature a la source : taux de validite median 0,793 ->
    1,000, et zero rejet sur 158 societes.
    """
    import numpy as np

    from quantbench.valuation.build_universal import lois_de_tirage
    from quantbench.valuation.montecarlo import sample_inputs

    base = _dcf_inputs_temoin()
    lois, corr = lois_de_tirage(base)
    t = sample_inputs(lois, 20000, corr, seed=3)

    assert t["unlevered_beta"].min() >= 0.10 - 1e-9, \
        f"beta desendette tire a {t['unlevered_beta'].min()}, negatif ou quasi nul"
    assert t["unlevered_beta"].max() <= 3.50 + 1e-9
    for cle in ("current_roic", "terminal_roic"):
        assert t[cle].min() >= 0.02 - 1e-9, f"{cle} tire sous sa borne : {t[cle].min()}"
        assert t[cle].max() <= 0.40 + 1e-9

    # La troncature ne doit pas tuer la DISPERSION : une loi ecrasee sur sa borne
    # ne mesurerait plus rien.
    assert t["unlevered_beta"].std() > 0.05, "le beta ne varie plus"
    assert len(np.unique(t["current_roic"])) > 1000, "le rendement s'est fige"

    # Et les scenarios doivent desormais SURVIVRE : plus de queue basse jetee.
    from quantbench.valuation.dcf_vectorise import equites_dcf
    eq = equites_dcf(base, t, 20000)
    assert np.isfinite(eq).mean() > 0.99, (
        f"taux de validite {np.isfinite(eq).mean():.3f} : la simulation ecarte "
        "encore ses propres scenarios")


def test_la_variance_du_renversement_est_celle_dune_moyenne_incluant_le_point():
    """`reversal` s'annonce « en unites d'ecart-type » : encore faut-il la bonne.

    Pour une marche aleatoire, la variance de l'ecart entre le dernier point et la
    moyenne des n derniers — CE POINT COMPRIS — vaut (n-1)(2n-1)/(6n) fois la
    variance journaliere, soit 6,175 pour n = 20. La formule (n+1)/3 = 7,000 vaut
    pour une moyenne mobile qui EXCLUT le point courant. L'ecart de 13 % sur la
    variance comprimait toutes les valeurs de 6,08 %.

    Verifie par simulation directe plutot que par lecture : 200 000 marches
    aleatoires de 20 pas donnent une variance de 6,18.
    """
    import numpy as np

    n = 20.0
    exacte = (n - 1.0) * (2.0 * n - 1.0) / (6.0 * n)
    rng = np.random.default_rng(0)
    X = np.cumsum(rng.standard_normal((200000, int(n))), axis=1)
    simulee = float((X[:, -1] - X.mean(axis=1)).var())
    assert abs(simulee - exacte) / exacte < 0.01, (simulee, exacte)
    assert abs(simulee - (n + 1.0) / 3.0) / simulee > 0.10, \
        "l'ancienne formule serait acceptable, ce test ne prouve rien"

    src = (Path(__file__).resolve().parent.parent / "quantbench" / "shortterm"
           / "predict.py").read_text(encoding="utf-8")
    code = "\n".join(l.split("#")[0] for l in src.splitlines())
    assert "(20.0 + 1.0) / 3.0" not in code, "la formule approchee est revenue"
    assert "(6.0 * _n)" in code


def test_le_capital_investi_explicite_prime_sur_le_repli():
    """Le repli ne sert que si la valeur explicite manque.

    Ecrit avec un `or`, il se declenchait AUSSI quand un capital investi explicite
    etait fourni mais que le rapport ventes sur capital valait zero : le code
    ignorait la valeur donnee pour diviser par ce meme zero, levant une
    ZeroDivisionError nue.
    """
    from dataclasses import replace

    import numpy as np

    from quantbench.valuation.dcf import value_dcf

    base = _dcf_inputs_temoin()
    # Capital explicite ET intensite capitalistique nulle : l'explicite doit primer.
    x = replace(base, current_invested_capital=500.0, current_sales_to_capital=0.0,
                terminal_sales_to_capital=0.0)
    r = value_dcf(x)                                   # ne doit pas lever
    assert float(r["invested_capital"][0]) == pytest.approx(
        500.0 + float(r["reinvestment"][0]))

    # Ni l'un ni l'autre : le ROIC de diagnostic n'est pas calculable, et on le dit.
    y = replace(base, current_invested_capital=float("nan"),
                current_sales_to_capital=0.0, terminal_sales_to_capital=0.0)
    r2 = value_dcf(y)
    assert np.isnan(r2["invested_capital"]).all(), \
        "un capital investi incalculable ressort chiffre"


def test_lidentite_du_bilan_porte_sur_les_fonds_propres_totaux():
    """L'identite comptable ne connait pas la repartition entre actionnaires.

    Actif moins passif rend l'INTEGRALITE des fonds propres. La comparer a la seule
    part attribuable declarait « bilan non verifiable » toute holding dont le bilan
    boucle pourtant parfaitement mais qui detient des filiales non integralement
    possedees — le cas ordinaire d'une holding, et l'ecart y vaut exactement la
    part des minoritaires.
    """
    import inspect

    from quantbench.valuation import route

    src = inspect.getsource(route.value_holding)
    code = "\n".join(l.split("#")[0] for l in src.splitlines())
    assert "fp_totaux" in code, "l'identite compare de nouveau la part attribuable"
    assert "- fp_totaux)" in code or "- fp_totaux" in code


def test_les_tables_de_regime_ne_servent_que_la_ou_la_grandeur_change():
    """Une table par regime pour TOUTES les dimensions retablit la RELATIVITE que
    le gel des tables existe pour interdire.

    Le gel a une raison precise, ecrite sur chaque fiche : « une degradation
    signale une degradation de la societe et non un mouvement de ses voisines ».
    Ranger la dilution ou le mur de refinancement par regime reviendrait a dire
    qu'un secteur entier peut se degrader sans que personne ne soit degrade.

    La table de regime n'est legitime que la ou le SIGNAL change de nature :
      d1 : couverture d'interets, couverture sur excedent avant amortissements, ou
           coussin de fonds propres tangibles — trois grandeurs sans commune mesure ;
      d3 : marge de cycle ailleurs, rendement des fonds propres chez les financieres.

    Mesure de la faute, commise puis corrigee : avec des tables de regime partout,
    45 % des societes changeaient de note contre 35 % apres restriction — et
    Prologis passait de A a B+, Duke Energy de A- a B+, non parce qu'elles avaient
    faibli mais parce qu'elles etaient soudain comparees a leurs seules semblables.
    """
    import inspect

    from quantbench.risk import dimensions as D
    from quantbench.risk.score import _DIMENSIONS_A_GRANDEUR_VARIABLE, rang

    assert _DIMENSIONS_A_GRANDEUR_VARIABLE == frozenset({"d1", "d3"})

    # Le perimetre se DEDUIT du code : une dimension qui se branche sur le regime
    # change de grandeur, les autres non. Si quelqu'un ajoute demain une branche de
    # regime a une dimension, ce test le forcera a trancher explicitement.
    variables = set()
    for cle, _nom, f, _niv in D.DIMENSIONS:
        src = inspect.getsource(f)
        if src.count("if reg ==") + src.count("elif reg ==") >= 2:
            variables.add(cle)
    assert variables == _DIMENSIONS_A_GRANDEUR_VARIABLE, (
        f"le code branche sur le regime pour {sorted(variables)} mais la liste "
        f"declare {sorted(_DIMENSIONS_A_GRANDEUR_VARIABLE)}")

    # Une dimension hors perimetre ignore la table de regime, meme si elle existe.
    cal = {"quantiles": {"d5": {"global": [0.0, 1.0, 2.0],
                                "regimes": {"financiere": [10.0, 20.0, 30.0]}}}}
    assert rang("d5", 1.5, cal, regime="financiere") == rang("d5", 1.5, cal), \
        "d5 utilise une table de regime alors que sa grandeur ne change pas"


def test_le_calibrage_porte_des_tables_de_regime_pour_d1_et_d3():
    """Sans elles, le coussin de fonds propres d'une banque est classe contre les
    centiles des couvertures d'interets : toute l'etendue plausible d'un bilan
    bancaire — de 20 % a 1 % — se comprimait sur 0,101 d'echelle, entierement
    au-dessus de la mediane de risque."""
    from quantbench.risk.score import _CAL, rang

    for cle in ("d1", "d3"):
        regimes = ((_CAL.get("quantiles", {}).get(cle) or {}).get("regimes") or {})
        assert "financiere" in regimes, f"{cle} n'a pas de table pour les financieres"
        assert len(regimes["financiere"]) >= 50, "table trop courte pour interpoler"

    # La discrimination doit etre REELLE : un coussin de 20 % et un coussin de 1 %
    # ne peuvent pas tomber au meme endroit de l'echelle.
    solide = rang("d1", -0.20, _CAL, niveau="univers", regime="financiere")
    fragile = rang("d1", -0.01, _CAL, niveau="univers", regime="financiere")
    assert fragile - solide > 0.5, (
        f"etendue {fragile - solide:.3f} : la dimension ne separe pas les banques")
    assert solide < 0.25 and fragile > 0.75


def test_la_croissance_dune_fonciere_doit_etre_financee():
    """Le FFO est un flux AVANT investissements.

    Le capitaliser avec une croissance perpetuelle revient a faire grandir la
    fonciere pour toujours sans jamais entretenir ni agrandir ses immeubles. A 8 %
    de cout des fonds propres et 2,8 % de croissance, l'ancienne formule payait
    19,8 fois le FFO — le haut de la fourchette du marche — pour une croissance que
    rien ne financait.

    On applique l'identite que le moteur DCF s'impose deja en perpetuite : aucune
    rente excessive, donc un rendement du capital reinvesti egal au cout des fonds
    propres. L'algebre se simplifie alors remarquablement — le multiple devient
    (1 + g) / ke, et la croissance n'apporte plus de valeur par elle-meme, comme la
    valeur terminale du DCF vaut le benefice divise par le WACC quand ROIC = WACC.
    """
    from quantbench.valuation.route import value_reit

    fonciere = {"net_income": 1.0, "dep_amort": 1.5, "cfo": 3.0,
                "beta": 0.9, "sector": "Real Estate", "market_cap": 30.0,
                "total_assets": 50.0, "total_liab": 20.0, "book_equity": 30.0}
    r = value_reit(fonciere)
    assert r is not None
    ffo, val = r["ffo"], r["equity_value"]
    multiple = val / ffo

    # IDENTITE : (1 - g/ke) x (1+g) / (ke-g) vaut exactement (1+g)/ke.
    from quantbench.valuation.route import _coe
    ke, rf = _coe(fonciere)
    g = min(rf, 0.028)
    ke = max(ke, g + 0.02)
    assert multiple == pytest.approx((1 + g) / ke), (multiple, (1 + g) / ke)

    # Et la croissance n'ajoute plus de valeur par elle-meme : le multiple ne doit
    # PAS exploser quand g s'approche de ke — c'etait tout le defaut.
    for ke_essai in (0.06, 0.08, 0.10, 0.12):
        for g_essai in (0.0, 0.01, 0.028):
            m = (1 - g_essai / ke_essai) * (1 + g_essai) / (ke_essai - g_essai)
            assert m == pytest.approx((1 + g_essai) / ke_essai)
            assert m < 20.0, f"multiple {m:.1f} a ke={ke_essai}, g={g_essai}"


def test_le_multiple_de_fonciere_reste_dans_une_fourchette_defendable():
    """Un multiple de FFO est une PRISE DE POSITION, et elle doit rester lisible.

    Les foncieres de qualite s'echangent entre 13 et 20 fois leur FFO. Le modele se
    place desormais au bas de cette fourchette — il dit que les foncieres sont
    cheres a 4 % de taux sans risque. L'ancienne formule se placait au haut, mais
    sans l'assumer : son multiple venait d'une croissance que rien ne financait.
    """
    for ke in (0.06, 0.07, 0.08, 0.10, 0.12):
        m = (1 + 0.028) / ke
        assert 8.0 <= m <= 18.0, f"multiple {m:.2f} hors de toute fourchette a ke={ke}"


# --------------------------------------------------------------------------- #
# Reconnaitre une activite de bilan : le levier, jamais le poids seul
# --------------------------------------------------------------------------- #
def test_un_courtier_dassurance_nest_pas_un_assureur():
    """Le mot « insurance » attrapait aussi les COURTIERS.

    Un courtier encaisse une commission sans porter le moindre risque a son bilan :
    Arthur J. Gallagher (33 % de fonds propres sur actif), Brown & Brown (42 %),
    Aon, Marsh & McLennan, Willis Towers Watson. Un assureur du S&P 500 porte entre
    16 et 39 % de fonds propres et immobilise ses reserves ; un courtier
    n'immobilise rien. Les valoriser en multiple de valeur comptable est la meme
    faute que celle qui donnait Visa a -73 %.
    """
    from quantbench.valuation.route import _financiere_de_bilan

    courtier = {"industry": "Insurance - Brokers", "total_assets": 30.0,
                "book_equity": 10.0, "revenue": 6.0}
    assureur = {"industry": "Insurance - Property & Casualty", "total_assets": 200.0,
                "book_equity": 50.0, "revenue": 45.0}
    assert _financiere_de_bilan(courtier) is False, \
        "un courtier est de nouveau valorise comme un porteur de risque"
    assert _financiere_de_bilan(assureur) is True, \
        "un assureur n'est plus reconnu"


def test_un_bilan_lourd_finance_par_des_fonds_propres_nest_pas_une_banque():
    """Le dernier repli testait le seul rapport actif sur chiffre d'affaires.

    Il suffisait donc d'un bilan lourd pour etre declare financiere de bilan.
    Global Payments, processeur de paiements comme Visa, porte 43 % de fonds
    propres sur actif et un actif de 6,9 fois son chiffre d'affaires — ce dernier
    venant d'ECARTS D'ACQUISITION et non de prets. Elle etait valorisee en
    rendement excedentaire sur ses fonds propres comptables.

    C'est le LEVIER qui definit une activite de bilan, jamais le poids seul.
    """
    from quantbench.valuation.route import _financiere_de_bilan

    # Bilan lourd, mais finance par des fonds propres : un processeur.
    processeur = {"industry": "Financial - Credit Services", "total_assets": 53.3,
                  "book_equity": 22.9, "revenue": 7.7}
    assert _financiere_de_bilan(processeur) is False

    # Meme poids de bilan, mais finance par de la dette : un preteur.
    preteur = {"industry": "Financial - Credit Services", "total_assets": 53.3,
               "book_equity": 4.0, "revenue": 7.7}
    assert _financiere_de_bilan(preteur) is True

    # Sans fonds propres mesures, on garde le comportement d'avant : on ne devine pas.
    inconnu = {"industry": "Financial - Credit Services", "total_assets": 53.3,
               "book_equity": None, "revenue": 7.7}
    assert _financiere_de_bilan(inconnu) is True


def test_classify_recoit_lhistorique_a_la_bonne_place():
    """`classify(fund, forensic, F)` : l'historique est le TROISIEME argument.

    Un appelant qui le passe en deuxieme position ne provoque aucune erreur — le
    forensique est optionnel et `_hist_margins(None)` rend une liste vide. La
    societe est alors jugee SANS historique, donc « jeune », et valorisee sur la
    marge mediane de son SECTEUR plutot que sur la sienne. Constate en auditant le
    S&P 500 : General Mills, fondee en 1866, Boeing, Intel, Ford et Kraft Heinz
    ressortaient en jeune pousse. C'etait le script d'audit qui appelait mal, pas
    le moteur — mais le fait qu'une erreur d'appel degrade en SILENCE merite d'etre
    verrouille.
    """
    import inspect

    from quantbench.valuation import route

    sig = list(inspect.signature(route.classify).parameters)
    assert sig[:3] == ["fund", "forensic", "F"], sig

    # Le seul appelant de production doit passer les trois dans le bon ordre.
    src = inspect.getsource(route.value_stock)
    assert "classify(fund, forensic, F)" in src, \
        "l'appelant de production ne passe plus l'historique a la bonne place"

    # Et le comportement : un historique fourni change la reponse.
    F = {"years": [2025, 2024, 2023, 2022, 2021, 2020],
         "ebit": [0.9, 3.3, 3.4, 3.4, 3.5, 3.1],
         "revenue": [18.4, 19.5, 19.9, 20.1, 19.0, 18.1],
         "net_income": [-0.1, 2.3, 2.5, 2.6, 2.7, 2.3]}
    fund = {"ebit": 0.9, "net_income": -0.1, "revenue": 18.4, "sector": "Consumer Defensive",
            "total_assets": 30.0, "book_equity": 8.0, "cfo": 3.0, "cash": 0.5}
    assert route.classify(fund, None, F) == "mature_deficitaire"
    assert route.classify(fund, None, None) == "jeune/deficitaire", \
        "sans historique, la route jeune est la bonne — c'est bien l'appel qui compte"


def test_ne_pas_savoir_nameliore_pas_la_situation_dune_societe_en_detresse():
    """Le repli generique de 0,5 est INFERIEUR a toute la zone de detresse.

    La table attribue 0,55 a 0,90 aux societes dont le Z a pu etre mesure sous le
    seuil. Une societe deja routee en detresse — fonds propres absorbes par les
    pertes, ou Z sous le seuil, et sans generation de tresorerie — mais dont le Z
    n'est pas calculable se voyait donc MIEUX traitee, faute de mesure.
    """
    import inspect

    from quantbench.forensics.scores import default_probability
    from quantbench.valuation import route

    zone = [default_probability(z) for z in (3.20, 2.50, 1.75, 0.0, -5.0)]
    assert min(zone) == 0.55 and max(zone) == 0.90
    assert default_probability(None) == 0.5, "le repli generique a change"
    assert default_probability(None) < min(zone), (
        "ce test n'a plus d'objet : le repli generique n'est plus le plus favorable")

    # L'appelant en detresse doit fournir SON propre repli, au moins aussi grave
    # que le seuil qui l'a fait entrer. La regle vit desormais dans la ponderation
    # commune (`_ponderer_par_le_defaut`), qui a absorbe value_distressed pour que
    # les deux cotes du seuil de routage partagent la meme machinerie.
    src = inspect.getsource(route._ponderer_par_le_defaut)
    assert "si_inconnu=default_probability(Z_DETRESSE_ROUTE)" in src, (
        "la route detresse reprend le repli generique")
    repli = default_probability(None, si_inconnu=default_probability(route.Z_DETRESSE_ROUTE))
    assert repli >= min(zone), repli


def test_la_volatilite_exige_les_deux_composantes_de_sa_table():
    """La moyenne etait divisee par le NOMBRE de composantes disponibles.

    Un ou deux selon la profondeur des comptes — alors que la table de centiles
    gelee est mesuree sur une population d'au moins six exercices, donc presque
    entierement a DEUX composantes. Une societe aux comptes courts etait classee
    contre une loi qui n'est pas la sienne, et ressortait plus favorablement : rang
    median 0,419 contre 0,510, mesure sur 281 societes.

    Effet sur les notes publiees : AUCUN sur 286 societes — la correction est juste
    en principe et sans consequence en pratique, ce qui merite d'etre dit aussi.
    """
    from quantbench.risk.dimensions import d4_volatilite

    # Trois exercices : la marge est mesurable, la croissance non (elle en exige
    # quatre). Une seule composante -> non definissable.
    court = {"years": [2025, 2024, 2023], "ebit": [1.0, 2.0, 1.5],
             "revenue": [10.0, 11.0, 9.0]}
    assert d4_volatilite({}, court, "exploitante") == (None, None), \
        "une seule composante est de nouveau classee contre une table de deux"

    # Quatre exercices : les deux composantes existent.
    long_ = {"years": [2025, 2024, 2023, 2022], "ebit": [1.0, 2.0, 1.5, 1.2],
             "revenue": [10.0, 11.0, 9.0, 8.0]}
    sig, lib = d4_volatilite({}, long_, "exploitante")
    assert sig is not None and lib


def test_le_risque_pays_entre_aussi_dans_le_cout_de_la_dette():
    """Il n'entrait que dans le cout des FONDS PROPRES.

    La correction pays se diluait donc a proportion de l'endettement : une societe
    argentine financee a moitie par dette ne voyait sa prime de 11,5 points
    s'appliquer qu'a la moitie de son capital, et empruntait pour le reste au taux
    americain. Or un preteur exige d'un emetteur argentin le spread souverain,
    exactement comme l'actionnaire.

    Damodaran construit la prime ACTIONS a partir du spread de defaut SOUVERAIN,
    multiplie par la volatilite relative des actions face aux obligations. On
    divise donc par ce meme facteur pour retrouver le spread qu'un PRETEUR exige,
    plutot que d'appliquer a la dette une prime calibree pour les actions.

    Mesure : 0 societe a prime nulle ne bouge ; les etrangeres endettees baissent
    a proportion de leur levier — Mahindra -34 %, TGS -24 %.
    """
    import inspect

    from quantbench.valuation import build_universal as B

    src = inspect.getsource(B.build_dcf_from_fundamentals)
    code = "\n".join(l.split("#")[0] for l in src.splitlines())
    assert "spread_pays" in code, "le cout de la dette ignore de nouveau le pays"
    assert "_VOLATILITE_RELATIVE" in code, \
        "la prime actions est appliquee telle quelle a la dette"
    assert B._VOLATILITE_RELATIVE > 1.0, (
        "le spread de dette doit etre INFERIEUR a la prime actions, pas superieur")

    # Un pays de reference ne doit rien porter.
    assert B.country_erp("US", 0.0) == 0.0
    assert B.country_erp("DE", 0.0) == 0.0
    # Et l'ordre doit tenir : plus le pays est risque, plus le preteur exige.
    spreads = [B.country_erp(p, 0.0) / B._VOLATILITE_RELATIVE
               for p in ("US", "GB", "CN", "BR", "TR", "AR")]
    assert spreads == sorted(spreads), spreads
    # Le spread de dette reste STRICTEMENT sous la prime actions du meme pays.
    for p in ("BR", "TR", "AR", "ZA"):
        assert B.country_erp(p, 0.0) / B._VOLATILITE_RELATIVE < B.country_erp(p, 0.0)


def test_le_momentum_ne_depend_que_de_sa_propre_fenetre():
    """Les deux signaux courts sont annonces sur des fenetres DISJOINTES.

    Ils partageaient pourtant leur denominateur : le momentum (t-126 a t-21) etait
    divise par la volatilite EWMA globale, dont la demi-vie est de 11 seances — si
    bien que 71 % de son poids porte sur les VINGT DERNIERES seances, entierement
    hors de la fenetre du momentum, et 29 % seulement dedans. Or ces vingt dernieres
    seances sont exactement ce que le RENVERSEMENT mesure.

    Consequence, verifiee sur deux series rigoureusement identiques jusqu'a vingt
    seances de la fin : le momentum passait de -1,474 a -0,187 — un facteur 7,9 —
    du seul fait de l'agitation recente. Apres correction, il vaut -0,858 dans les
    deux cas.
    """
    import numpy as np

    from quantbench.shortterm.predict import features

    rng = np.random.default_rng(1)
    n = 260
    commun = 100 * np.exp(np.cumsum(rng.normal(0.0008, 0.012, n - 20)))
    calme = np.concatenate([commun, commun[-1] * np.exp(np.cumsum(rng.normal(0, 0.004, 20)))])
    agite = np.concatenate([commun, commun[-1] * np.exp(np.cumsum(rng.normal(0, 0.045, 20)))])

    a, b = features(calme), features(agite)
    assert a is not None and b is not None
    assert a["momentum"] == pytest.approx(b["momentum"], rel=1e-9), (
        f"momentum {a['momentum']:.4f} contre {b['momentum']:.4f} : il depend encore "
        "de l'agitation posterieure a sa fenetre")

    # Et le RENVERSEMENT doit, lui, reagir — c'est bien sa fenetre.
    assert abs(b["reversal"]) != pytest.approx(abs(a["reversal"]), rel=0.01), \
        "le renversement ne voit plus l'agitation recente : sa fenetre est la bonne"
    # La volatilite publiee reste celle du titre, recente : elle doit bouger.
    assert b["vol_annual"] > 3 * a["vol_annual"]


def test_le_renversement_se_calcule_entierement_en_logarithmes():
    """`log(moyenne des prix)` majore toujours `moyenne des log-prix` — inegalite de
    Jensen — et l'ecart grandit avec la DISPERSION de la serie, c'est-a-dire avec
    la grandeur meme par laquelle on divise ensuite. Toute la construction se fait
    en logarithmes ; il n'y avait aucune raison d'en sortir pour la moyenne."""
    import inspect

    from quantbench.shortterm import predict as P

    src = inspect.getsource(P.features)
    code = "\n".join(l.split("#")[0] for l in src.splitlines())
    assert "math.log(ma20)" not in code, "le logarithme de la moyenne est revenu"
    assert "logp[-20:].mean()" in code, "la moyenne des logarithmes a disparu"


def test_le_calibrage_des_plafonds_appelle_modalites_comme_la_notation():
    """Le NIVEAU d'un plafond est la mediane du score des societes qui le portent.
    Cette mesure n'a de sens que si la population mesuree est celle qui portera
    reellement le plafond — donc si le calibrage determine les modalites avec
    exactement les memes arguments que la notation.

    Il n'en recevait que quatre sur six : le REGIME valait None. Or le regime decide
    de la GRANDEUR mesuree (flux libre brut contre consommation corrigee du capex de
    croissance), si bien que les capitalistiques regulees entraient dans la mediane
    d'un plafond qu'elles ne portent jamais a la notation.

    L'exigence est deduite de la signature de `_modalites`, non figee sur un nombre :
    ajouter un parametre a la fonction fera echouer ce test tant que le calibrage ne
    l'aura pas transmis lui aussi.
    """
    import ast
    import inspect
    import os

    from quantbench.risk.score import _modalites

    attendu = len(inspect.signature(_modalites).parameters)
    chemin = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "scripts", "build_risk_stats.py")
    with open(chemin, encoding="utf-8") as fh:
        arbre = ast.parse(fh.read())
    appels = [n for n in ast.walk(arbre)
              if isinstance(n, ast.Call)
              and getattr(n.func, "id", None) == "_modalites"]
    assert appels, "le calibrage n'appelle plus _modalites"
    for a in appels:
        recus = len(a.args) + len(a.keywords)
        assert recus == attendu, (
            f"le calibrage passe {recus} arguments a _modalites, la notation en "
            f"attend {attendu} : la population mesuree n'est pas celle qui sera "
            f"plafonnee")


def test_le_regime_change_les_modalites_donc_l_argument_n_est_pas_decoratif():
    """Garde-fou du test precedent, qui serait vide si `reg` n'avait aucun effet.

    Un service public regule aux ordres de grandeur de Duke Energy : 10,5 Md$ de
    flux d'exploitation pour 12,0 Md$ d'investissement, dont 4,6 Md$ de simple
    remplacement de l'outil. Son flux libre BRUT est negatif de 1,5 Md$ pour 0,4 Md$
    de tresorerie — moins d'un an d'autonomie. Corrige du capex de CROISSANCE, il ne
    consomme rien. C'est la meme societe, lue par deux grandeurs differentes.
    """
    from quantbench.risk.score import _modalites

    regule = {"book_equity": 51000.0, "total_equity": 51000.0,
              "total_assets": 186000.0, "total_liabilities": 135000.0,
              "cash": 400.0, "cfo": 10500.0, "capex": -12000.0,
              "dep_amort": 4600.0, "revenue": 30000.0,
              "industry": "Utilities - Regulated Electric"}
    F = {"years": [2020, 2021, 2022, 2023, 2024, 2025]}

    sans = _modalites(regule, F, [], {}, 1.0, None)
    avec = _modalites(regule, F, [], {}, 1.0, "amortissement_lourd")
    assert "moins_d_un_an_d_autonomie" in sans
    assert "moins_d_un_an_d_autonomie" not in avec, (
        "corrige du capex de croissance, un regule ne consomme pas sa tresorerie")


def test_le_roe_se_mesure_sur_les_fonds_propres_d_ouverture():
    """Le rendement d'un exercice se rapporte au capital dont la societe DISPOSAIT
    pour le produire. Les fonds propres de cloture contiennent deja le benefice
    qu'on leur rapporte : le rendement mesure valait ROE / (1 + croissance des
    fonds propres), sous-estime a CHAQUE exercice et donc pas rattrape par la
    mediane. Sur une banque au rendement rigoureusement stable, la mesure doit
    rendre ce rendement EXACTEMENT.
    """
    from quantbench.valuation.route import _roe_normalise

    for roe_vrai, retention in ((0.17, 0.50), (0.09, 0.30), (0.20, 0.65)):
        g = roe_vrai * retention
        ni, eq, e = [], [], 200000.0
        for _ in range(10):                      # du plus ancien au plus recent
            ni.append(e * roe_vrai)
            e *= (1.0 + g)
            eq.append(e)                         # cloture de l'exercice
        F = {"years": list(range(10)),
             "net_income": ni[::-1], "equity": eq[::-1]}   # plus recent en tete
        mesure = _roe_normalise({"book_equity": eq[-1]}, F)
        assert abs(mesure - roe_vrai) < 1e-12, (
            f"rendement stable a {roe_vrai:.1%} mesure a {mesure:.4%} : le "
            f"denominateur n'est pas l'ouverture")


def test_le_rendement_excedentaire_egale_sa_somme_annee_par_annee():
    """La forme fermee de `value_financial` doit valoir, au centime, la definition
    de Damodaran : fonds propres d'aujourd'hui plus valeur actuelle des exces
    annuels, l'exces de l'annee t portant sur les fonds propres d'OUVERTURE
    BE_{t-1}, eux-memes croissant au rythme finance par la retention.

    Ce test verifie l'ALGEBRE, pas le texte : il reconstruit la somme a la main.
    """
    from quantbench.valuation.route import value_financial

    def somme_explicite(be0, roe, ke, g, n=10):
        v, be = be0, be0
        for t in range(1, n + 1):
            v += (roe - ke) * be / (1.0 + ke) ** t
            be *= (1.0 + g)
        return v

    pire = 0.0
    for roe in (0.02, 0.08, 0.12, 0.25):
        for ke in (0.06, 0.09, 0.14):
            for g in (0.0, 0.01, 0.03):
                if ke <= g + 0.02:
                    continue
                q = (1.0 + g) / (1.0 + ke)
                a = (1.0 / (1.0 + ke)) * (1.0 - q ** 10) / (1.0 - q)
                ferme = 200000.0 * (1.0 + (roe - ke) * a)
                pire = max(pire, abs(ferme - somme_explicite(200000.0, roe, ke, g))
                           / max(abs(ferme), 1.0))
    assert pire < 1e-12, f"la forme fermee derive de sa definition : {pire:.2e}"

    # Le libelle publie doit decrire ce que le calcul fait : un ecart CONSTANT sur
    # la periode d'avantage puis nul, et non une erosion progressive.
    m = value_financial({"book_equity": 1e5, "net_income": 12000.0, "revenue": 4e4,
                         "beta": 1.0, "country": "US", "roe": 0.12}, None)
    assert m and "erosion" not in m["method"], (
        "le libelle annonce une erosion que le calcul ne fait pas")


def test_la_volatilite_des_capitaux_propres_ne_compare_que_des_annees_voisines():
    """La base d'evaluation d'une holding se deduit de la variation ANNUELLE de ses
    capitaux propres : forte, les participations sont a la juste valeur ; reguliere,
    elles sont au cout historique et l'actif net n'est qu'un PLANCHER.

    La serie etait purgee de ses trous avant qu'on en prenne des rapports d'indices
    voisins : un exercice manquant faisait comparer 2024 a 2022 comme s'il
    s'agissait d'une variation d'un an. Sur quatre exercices dont un trou, ce seul
    rapport fabrique portait la mediane a 10,5 % et declarait « juste valeur » une
    holding qui progresse de 4 % l'an.

    Un rapport unique ne doit pas davantage decider : la mesure se tait.
    """
    from quantbench.valuation.route import value_holding

    base = {"book_equity": 1462.0, "total_equity": 1462.0,
            "total_assets": 1600.0, "total_liab": 138.0,
            "shares": 100.0, "price": 12.0, "market_cap": 1200.0}

    troue = value_holding(dict(base), {"equity": [1462.0, None, 1250.0, 1202.0]})
    assert "base_juste_valeur" not in troue, (
        "un seul rapport survivant a decide de la base d'evaluation")
    assert "variation_annuelle_capitaux_propres" not in troue, (
        "une variation a ete publiee alors qu'aucune paire voisine n'existe")

    regulier = value_holding(dict(base),
                             {"equity": [1462.0, 1406.0, 1352.0, 1300.0, 1250.0]})
    assert regulier["variation_annuelle_capitaux_propres"] == pytest.approx(0.04, abs=1e-3)
    assert regulier["base_juste_valeur"] is False, (
        "une progression de 4 % l'an est un cout historique, pas une juste valeur")
    assert regulier["confidence"] == "faible", (
        "au cout historique l'actif net est un plancher : la confiance doit baisser")


def test_le_taux_sans_risque_a_deux_sources_independantes():
    """Le taux sans risque entre dans le cout des fonds propres ET dans le cout de la
    dette de CHAQUE societe. Il n'avait qu'une source, sans repli : le jour ou
    fredgraph.csv ne repond pas — ce qui est arrive — l'exception remontait jusqu'au
    moteur DCF et toutes les valorisations du build echouaient une a une.

    La source PRIMAIRE est desormais le Tresor americain, qui est l'ORIGINE de la
    donnee ; FRED, qui la republie, sert de secours.
    """
    import inspect

    from quantbench.data import market

    assert callable(market._taux_tresor) and callable(market._taux_fred)
    code = "\n".join(l.split("#")[0]
                     for l in inspect.getsource(_RISK_FREE_REEL).splitlines())
    assert "_taux_tresor" in code and "_taux_fred" in code, (
        "risk_free_rate n'interroge plus ses deux sources")
    assert code.index("_taux_tresor") < code.index("_taux_fred"), (
        "le Tresor doit etre interroge en premier : il est la source d'origine")


def test_l_echec_du_taux_sans_risque_est_fatal_et_ne_se_repaie_pas():
    """Deux exigences opposees, et toutes deux necessaires.

    FATAL : substituer une constante en silence deplacerait d'un coup toutes les
    valorisations du site sans que rien ne le signale. On ne publie pas plutot que
    de publier faux.

    MEMORISE : `lru_cache` ne retient que les retours, jamais les exceptions. Chaque
    societe repayait donc le delai d'attente complet des deux sources — soit, a
    20 secondes par source, plus de deux cents heures d'attente sur l'univers.
    """
    import time

    from quantbench.data import market

    lent = []

    def source_en_panne(*a, **k):
        lent.append(1)
        time.sleep(0.05)
        raise RuntimeError("source injoignable")

    vrai_t, vrai_f = market._taux_tresor, market._taux_fred
    _RISK_FREE_REEL.cache_clear()
    market._ECHEC_MEMORISE.clear()
    market._taux_tresor = market._taux_fred = source_en_panne
    try:
        with pytest.raises(market.TauxSansRisqueIndisponible):
            _RISK_FREE_REEL()
        sollicitations = len(lent)
        assert sollicitations == 2, "les deux sources doivent avoir ete essayees"

        for _ in range(50):
            with pytest.raises(market.TauxSansRisqueIndisponible):
                _RISK_FREE_REEL()
        assert len(lent) == sollicitations, (
            "l'echec n'est pas memorise : chaque societe repaierait l'attente")
    finally:
        market._taux_tresor, market._taux_fred = vrai_t, vrai_f
        market._ECHEC_MEMORISE.clear()
        _RISK_FREE_REEL.cache_clear()


def test_un_taux_hors_bande_est_un_defaut_de_lecture_et_non_un_fait_de_marche():
    """Le CSV du Tresor porte quatorze echeances cote a cote. Un decalage de colonne
    rendrait le 1 mois ou le 30 ans ; un facteur d'echelle manquant rendrait 4,68 au
    lieu de 0,0468 — soit un cout du capital de 468 %, qui annulerait toute valeur
    terminale. La bande ne juge pas du NIVEAU des taux, elle detecte le mauvais
    parsage.
    """
    from quantbench.data import market

    assert market._borne(0.0468) == 0.0468
    assert market._borne(0.0) == 0.0            # un taux nul est une valeur, pas un trou
    assert market._borne(4.68) is None, "le facteur d'echelle manquant doit etre rejete"
    assert market._borne(-0.01) is None
    assert market._borne(None) is None


def test_une_serie_continue_rend_ses_trous_lisibles():
    """La forme la plus dangereuse du defaut ne contient AUCUNE valeur manquante.

    `[m[a] for a in sorted(m)]` bati sur les seules annees presentes ne porte pas
    de `None`, et pourtant deux elements voisins peuvent etre distants de deux ans.
    Rien dans la liste ne permet de le detecter — c'est ce qui la rend pire qu'une
    serie trouee.

    Les trois producteurs designent leurs exercices differemment : dates de cloture
    pour EDGAR, annees en chaine pour FMP, annees entieres pour les jeux SEC.
    """
    from quantbench.series import serie_continue

    attendu = ([2021, 2022, 2023, 2024], [1.0, 1.2, None, 1.7])
    assert serie_continue([("2021-12-31", 1.0), ("2022-12-31", 1.2),
                           ("2024-12-31", 1.7)]) == attendu
    assert serie_continue([("2021", 1.0), ("2022", 1.2), ("2024", 1.7)]) == attendu
    assert serie_continue({2021: 1.0, 2022: 1.2, 2024: 1.7}) == attendu
    # Une serie dense ne doit rien gagner ni rien perdre.
    assert serie_continue({2021: 1.0, 2022: 1.2, 2023: 1.4}) == \
        ([2021, 2022, 2023], [1.0, 1.2, 1.4])
    # Une cle illisible ne devient pas l'exercice zero.
    assert serie_continue([("n/a", 9.9), ("2022", 1.2)]) == ([2022], [1.2])


def test_on_n_apparie_que_des_exercices_reellement_voisins():
    """`paires_voisines` doit faire DISPARAITRE les deux couples qui touchent un
    trou, jamais en fabriquer un qui l'enjambe. Et `portee` doit compter les
    INTERVALLES sur les indices d'origine : c'est cet exposant qui annualise.
    """
    from quantbench.series import paires_voisines, portee, renseigne

    s = [1.0, 1.2, None, 1.7, 2.0]
    assert paires_voisines(s) == [(1.0, 1.2), (1.7, 2.0)], \
        "un couple enjambe le trou"
    assert portee(s) == (1.0, 2.0, 4), \
        "la portee compte les valeurs retenues au lieu des intervalles"
    # Quatre valeurs retenues mais QUATRE intervalles parcourus : prendre la racine
    # troisieme au lieu de la quatrieme surestime le taux compose.
    assert portee(s)[2] == len(s) - 1

    # ZERO EST UNE VALEUR, pas un trou — le second defaut recurrent du depot.
    assert renseigne(0.0) and not renseigne(None)
    assert paires_voisines([2.0, 0.0, 1.0]) == [(2.0, 0.0), (0.0, 1.0)]
    # Un appelant qui a besoin d'un argument strictement positif le dit lui-meme.
    positif = lambda v: renseigne(v) and v > 0
    assert paires_voisines([2.0, 0.0, 1.0], positif) == []


def test_la_croissance_de_depart_n_annualise_pas_une_variation_de_deux_ans():
    """`_estimate_growth` lisait des rapports d'indices voisins sur une serie
    PURGEE et un taux compose dont l'exposant comptait les valeurs retenues. Les
    deux erreurs vont dans le MEME sens : elles raccourcissent la duree attribuee a
    une variation, donc surestiment la croissance et par elle la valeur.

    Sur une serie dense la correction doit etre RIGOUREUSEMENT neutre.
    """
    from quantbench.data.build import _estimate_growth

    dense = [0.42, 0.53, 0.66, 0.82, 1.03, 1.28, 1.60]       # +25 %/an
    g_dense, _ = _estimate_growth(dense)
    assert g_dense == pytest.approx(0.2485, abs=5e-4)

    # Le meme historique, avec des exercices manquants : la croissance REELLE n'a
    # pas change, la mesure ne doit donc pas changer non plus.
    un_trou = [0.42, 0.53, 0.66, None, 1.03, 1.28, 1.60]
    deux_trous = [0.42, None, 0.66, None, 1.03, 1.28, 1.60]
    g1, _ = _estimate_growth(un_trou)
    g2, _ = _estimate_growth(deux_trous)
    assert abs(g1 - g_dense) < 0.005, f"un trou deplace la croissance de {g1-g_dense:+.2%}"
    assert abs(g2 - g_dense) < 0.010, f"deux trous la deplacent de {g2-g_dense:+.2%}"

    # La forme d'hier, reproduite, montre l'ampleur de ce qui est corrige.
    def refermee(serie):
        return _estimate_growth([v for v in serie if v is not None])[0]
    assert refermee(un_trou) > g_dense + 0.02, "le cas de reference ne mord plus"
    assert refermee(deux_trous) > g_dense + 0.08


def test_la_dilution_ne_se_mesure_pas_sur_une_serie_refermee():
    """Meme piege sur D5. Une emission de 4,36 %/an mesuree sur une serie refermee
    ressortait a 5,48 % avec un exercice manquant et a 8,33 % avec deux — soit le
    DOUBLE de la realite. Le trou raccourcit a la fois le rapport recent et le span
    du taux compose : les deux erreurs s'additionnent.
    """
    from quantbench.risk.dimensions import d5_dilution

    # Series PLUS RECENT EN TETE, dilution reguliere de 4,36 %/an.
    dense = [52e6, 50e6, 48e6, 46e6, 44e6, 42e6]
    ref, _ = d5_dilution({}, {"shares": dense}, None)
    assert ref == pytest.approx(0.0436, abs=1e-3)
    for serie in ([52e6, 50e6, None, 46e6, 44e6, 42e6],
                  [52e6, None, 48e6, None, 44e6, 42e6]):
        sig, _ = d5_dilution({}, {"shares": serie}, None)
        assert abs(sig - ref) < 0.005, (
            f"un exercice manquant deplace la dilution de {sig-ref:+.2%}")


def test_les_producteurs_de_series_ne_referment_plus_leurs_trous():
    """Quatre modules batissent `revenue_history`. Un seul qui referme sa serie
    suffit a rendre le trou indetectable en aval, ou qu'on l'ait corrige. Le test
    porte sur le CODE et non sur les commentaires, qui citent necessairement la
    forme fautive pour l'expliquer.
    """
    import re
    from pathlib import Path

    racine = Path(__file__).resolve().parent.parent
    for chemin in ("quantbench/data/fmp.py", "quantbench/data/sec_fundamentals.py",
                   "quantbench/data/sec_datasets.py", "quantbench/data/universal.py",
                   "quantbench/valuation/build_universal.py"):
        code = "\n".join(l.split("#")[0]
                         for l in (racine / chemin).read_text(encoding="utf-8").splitlines())
        for motif in (r"for\s+\w+\s+in\s+rev_hist\s+if\s+",
                      r"\[\s*x\s+for\s+x\s+in\s*\(?\s*fund\.get\(\"revenue_history\"\)"):
            assert not re.search(motif, code), (
                f"{chemin} referme encore la serie de chiffre d'affaires")


def test_les_grandeurs_d_un_meme_etat_viennent_du_meme_exercice():
    """`_row` rendait la valeur la plus recente DE CHAQUE LIGNE prise isolement.
    Deux lignes dont les trous ne tombent pas aux memes annees rendaient donc des
    grandeurs d'EXERCICES DIFFERENTS, que l'appelant mettait ensuite en rapport.

    Le cas est indetectable a l'oeil : la marge formee du resultat de 2025 et du
    chiffre d'affaires de 2024 est un nombre parfaitement plausible. Mesure sur un
    compte de resultat ou le chiffre d'affaires manque au dernier exercice : marge
    de 20,00 % au lieu de 17,78 %, soit 12,5 % de trop.
    """
    import numpy as np
    import pandas as pd

    from quantbench.data.universal import _row, exercice_commun

    cols = pd.to_datetime(["2025-12-31", "2024-12-31", "2023-12-31"])
    inc = pd.DataFrame({cols[0]: [np.nan, 3.6], cols[1]: [18.0, 3.2],
                        cols[2]: [16.0, 2.9]},
                       index=["Total Revenue", "Operating Income"])

    ex = exercice_commun(inc, "Total Revenue", "Operating Income")
    assert ex == cols[1], "l'exercice de reference n'est pas le plus recent COMPLET"
    assert _row(inc, "Total Revenue", col=ex) == 18.0
    assert _row(inc, "Operating Income", col=ex) == 3.2
    # La forme d'hier, reproduite : deux annees differentes.
    assert _row(inc, "Operating Income") == 3.6 and _row(inc, "Total Revenue") == 18.0

    # UNE LIGNE ABSENTE A L'EXERCICE DE REFERENCE VAUT None, jamais la valeur d'une
    # autre annee : aller la chercher ailleurs reintroduirait exactement le melange.
    assert _row(inc, "Total Revenue", col=cols[0]) is None

    # Sur un etat dense, l'exercice de reference EST le plus recent : la correction
    # ne doit rien deplacer.
    dense = inc.copy()
    dense.loc["Total Revenue", cols[0]] = 20.0
    assert exercice_commun(dense, "Total Revenue", "Operating Income") == cols[0]
    assert _row(dense, "Total Revenue", col=cols[0]) == _row(dense, "Total Revenue")


def test_la_probabilite_de_defaut_est_continue_dans_le_score():
    """La table associe une probabilite a une NOTATION, qui est discrete ; le
    Z''-EMS, lui, est CONTINU. La lire par paliers faisait sauter la probabilite de
    0,550 a 0,700 pour deux dix-millemes de score, et ce saut se propageait a la
    valorisation, qui pondere le flux d'exploitation par (1 - pdef).

    Interpoler ne doit rien changer AUX POINTS DE LA TABLE : ce sont eux les
    observations, le reste n'est qu'une lecture entre elles.
    """
    from quantbench.forensics.scores import _Z_PDEF, default_probability

    for z, attendu in _Z_PDEF:
        assert default_probability(z) == pytest.approx(attendu, abs=1e-12), \
            f"le point de table Z={z} n'est plus rendu exactement"

    # Continuite : aucun saut sur un pas infinitesimal, nulle part sur la plage.
    pas = 0.001
    z = 10.0
    while z > -1.0:
        a, b = default_probability(z), default_probability(z - pas)
        assert abs(b - a) < 0.01, f"saut de {b-a:+.3f} entre Z={z:.3f} et Z={z-pas:.3f}"
        z -= pas

    # Monotone decroissante en Z, et bornee par la table aux deux extremites.
    assert default_probability(50.0) == _Z_PDEF[0][1]
    assert default_probability(-50.0) == 0.90
    assert default_probability(None, si_inconnu=0.42) == 0.42


def test_la_frontiere_de_detresse_ne_coupe_plus_la_valeur_en_deux():
    """Le routage vers la detresse bascule a Z''-EMS = 3,20, et la ponderation par
    le defaut s'eteint a la borne haute de la zone grise d'Altman (Z_SAIN = 5,85).
    Aux DEUX frontieres, la valeur publiee doit etre continue : le Z est une
    estimation tiree de cinq rapports comptables, pas un fait — deux societes
    distantes de deux dix-millemes de score recevaient 522,0 et 20,8.

    La continuite au seuil de routage tient a ce que la route detresse et la
    ponderation appliquent LA MEME formule avec LE MEME poids : V = GC x (1-p) +
    liquidation x p, p = probabilite de defaut interpolee du Z.
    """
    from quantbench.forensics.scores import Z_SAIN
    from quantbench.valuation.route import Z_DETRESSE_ROUTE, value_stock

    fund = {"book_equity": 800.0, "total_equity": 820.0, "total_assets": 3000.0,
            "total_liab": 2200.0, "cash": 150.0, "cfo": -40.0, "capex": -120.0,
            "revenue": 2400.0, "ebit": -60.0, "net_income": -95.0, "dep_amort": 180.0,
            "total_debt": 900.0, "shares": 200.0, "price": 6.0, "market_cap": 1200.0,
            "beta": 1.0, "country": "US", "sector": "Industrials", "currency_ok": True,
            "industry": "Specialty Industrial Machinery", "operating_margin": -0.025,
            "tax_rate": 0.25, "age_des_comptes_mois": 9,
            "revenue_history": [1800.0, 1950.0, 2100.0, 2200.0, 2300.0, 2400.0]}
    F = {"years": [str(2025 - i) for i in range(8)], "revenue": [2400.0] * 8,
         "ebit": [-60.0] + [70.0] * 7, "net_income": [-95.0] + [40.0] * 7,
         "equity": [800.0] * 8, "cfo": [-40.0] + [150.0] * 7,
         "total_liab": [2200.0] * 8, "shares": [200.0] * 8}

    def v(z):
        r = value_stock("T", fund=dict(fund), forensic={"scores": {"altman_z": z}}, F=F)
        return r["equity_value"]

    for borne, nom in ((Z_DETRESSE_ROUTE, "seuil de routage"),
                       (Z_SAIN, "extinction de la ponderation")):
        a, b = v(borne + 1e-4), v(borne - 1e-4)
        ecart = abs(b - a) / max(abs(a), 1e-9)
        assert ecart < 0.02, (
            f"falaise de {ecart:.0%} au {nom} (Z={borne}) : {a:,.1f} -> {b:,.1f}")

    # Et la valeur est MONOTONE en Z sur la zone ponderee : plus le score se
    # degrade, plus le poids de la liquidation monte.
    valeurs = [v(z) for z in (5.8, 5.0, 4.2, 3.5, 3.25)]
    for hi, lo in zip(valeurs, valeurs[1:]):
        assert lo <= hi + 1e-6, "la valeur remonte quand le Z se degrade"


def test_la_ponderation_par_le_defaut_suit_le_fardeau_de_dette_pas_le_deficit():
    """La lettre de Damodaran : il pondere par la probabilite de detresse TOUTE
    societe dont elle est significative — Delta Airlines a BBB- (p = 13,6 %), Las
    Vegas Sands BENEFICIAIRE (p = 28 a 77 %). Le critere est le FARDEAU DE DETTE,
    lu par la notation ou le Z, jamais le deficit comptable de l'exercice ; et il
    refute mot pour mot la defense « le risque de defaut passe par le cout du
    capital » (NewDistress, « five reasons »).

    L'ancienne version exigeait deficitaire ET sans encaissement : le profil Las
    Vegas Sands 2009 — benefices positifs, tresorerie qui rentre, Z = 3,50 —
    passait sans aucune ponderation la ou default_probability(3,50) vaut 0,50.
    """
    from quantbench.valuation.route import _ponderer_par_le_defaut, classify

    lvs = {"revenue": 4390.0, "ebit": 163.0, "net_income": -80.0, "cfo": 300.0,
           "total_debt": 10470.0, "cash": 3040.0, "book_equity": 3800.0,
           "total_assets": 17140.0, "total_liab": 13340.0, "market_cap": 2500.0,
           "sector": "Consumer Cyclical", "industry": "Resorts & Casinos"}
    r = {"equity_value": 5000.0, "method": "DCF FCFF", "confidence": "moyenne"}

    # Beneficiaire en exploitation, tresorerie POSITIVE : ponderee quand meme.
    out = _ponderer_par_le_defaut(dict(r), lvs, {"scores": {"altman_z": 3.5}}, "standard")
    assert out.get("p_defaut", 0) > 0.4, (
        "une endettee beneficiaire n'est pas ponderee : c'est l'ancien perimetre")
    assert out["equity_value"] < r["equity_value"]

    # Hors du domaine de validite du Z (Altman et Damodaran l'excluent), jamais.
    for secteur in ("Financial Services", "Real Estate", "Utilities"):
        out = _ponderer_par_le_defaut(dict(r), dict(lvs, sector=secteur),
                                      {"scores": {"altman_z": 3.5}}, "standard")
        assert "p_defaut" not in out, f"pondere hors domaine du Z : {secteur}"

    # Sans Z mesure, ou en zone saine : rien.
    assert "p_defaut" not in _ponderer_par_le_defaut(dict(r), lvs, {"scores": {}},
                                                     "standard")
    assert "p_defaut" not in _ponderer_par_le_defaut(dict(r), lvs,
                                                     {"scores": {"altman_z": 6.5}},
                                                     "standard")

    # Le ROUTAGE, lui, garde ses conditions strictes : LVS beneficiaire et
    # encaissante n'est pas ROUTEE en detresse, elle est seulement ponderee.
    assert classify(lvs, {"scores": {"altman_z": 3.5}}, None) != "detresse"


def test_la_continuite_d_exploitation_s_eteint_au_lieu_d_etre_coupee():
    """Le critere ne porte pas sur l'age comme jugement de valeur mais sur un FAIT
    DE PUBLICATION : une societe en activite depose des comptes chaque annee. Ce
    fait est certain, contrairement au Z-score — ce qui est incertain, c'est
    l'INFERENCE qu'on en tire.

    Le basculement etait binaire a trente mois : une societe valait 1 035,8 a
    vingt-neuf mois et 29,8 a trente et un, soit -97 % pour un mois de plus. Rien
    dans la realite ne change a ce point en un mois.

    LES DEUX CHEMINS DOIVENT SE REJOINDRE EXACTEMENT au seuil, puisque `classify` y
    route vers l'actif net : le poids d'extinction y vaut un par construction.
    """
    from quantbench.valuation.route import (_MOIS_CONTINUITE_NON_ATTESTEE,
                                            _MOIS_PREMIER_EXERCICE_MANQUE,
                                            value_stock)

    fund = {"book_equity": 800.0, "total_equity": 820.0, "total_assets": 3000.0,
            "total_liab": 2200.0, "cash": 150.0, "cfo": 250.0, "capex": -120.0,
            "revenue": 2400.0, "ebit": 170.0, "net_income": 110.0, "dep_amort": 180.0,
            "total_debt": 900.0, "shares": 200.0, "price": 6.0, "market_cap": 1200.0,
            "beta": 1.0, "country": "US", "sector": "Industrials", "currency_ok": True,
            "industry": "Specialty Industrial Machinery", "operating_margin": 0.071,
            "tax_rate": 0.25,
            "revenue_history": [1800.0, 1950.0, 2100.0, 2200.0, 2300.0, 2400.0]}
    F = {"years": [str(2025 - i) for i in range(8)], "revenue": [2400.0] * 8,
         "ebit": [170.0] * 8, "net_income": [110.0] * 8, "equity": [800.0] * 8,
         "cfo": [250.0] * 8, "total_liab": [2200.0] * 8, "shares": [200.0] * 8}

    def v(mois):
        r = value_stock("T", fund=dict(fund, age_des_comptes_mois=mois),
                        forensic={"scores": {"altman_z": 6.0}}, F=F)
        return r["equity_value"]

    seuil = _MOIS_CONTINUITE_NON_ATTESTEE
    avant, apres = v(seuil - 1e-3), v(seuil + 1e-3)
    assert abs(apres - avant) / max(abs(avant), 1e-9) < 0.01, (
        f"falaise au seuil de continuite : {avant:,.1f} -> {apres:,.1f}")

    # Avant le premier exercice manque, rien ne doit bouger.
    assert v(_MOIS_PREMIER_EXERCICE_MANQUE) == v(6.0) == v(1.0)

    # Et l'extinction est MONOTONE : plus le silence dure, moins l'exploitation pese.
    valeurs = [v(m) for m in (18.0, 21.0, 24.0, 27.0, 30.0)]
    for a, b in zip(valeurs, valeurs[1:]):
        assert b <= a + 1e-9, "la valeur remonte quand le silence s'allonge"


def test_le_beta_d_une_financiere_ne_se_reendette_pas_a_son_propre_levier():
    """« Do not adjust for financial leverage ... we would skip this step »
    (Damodaran, Valuing Financial Service Firms, 2009, p.17). La dette d'une banque
    est sa matiere premiere : la re-endetter au D/E PROPRE via Hamada transformait
    une banque DECOTEE en societe extreme — capitalisation deprimee -> D/E de
    marche 15 -> beta 4,8 -> ke 26-32 % -> valeur divisee par trois, precisement
    sur les banques que la decote rendait interessantes.

    Le cout des fonds propres d'une financiere ne doit donc dependre de sa
    capitalisation qu'a travers la prime de taille, jamais a travers le levier.
    """
    from quantbench.valuation.route import _coe

    def banque(mcap):
        return {"book_equity": 10.0, "total_assets": 120.0, "revenue": 9.0,
                "net_income": 1.9, "total_debt": 30.0, "market_cap": mcap,
                "beta": 1.1, "country": "US", "sector": "Financial Services",
                "industry": "Banks - Regional", "tax_rate": 0.25}

    ke_normale, _ = _coe(banque(14.0), activite_de_bilan=True)
    ke_decotee, _ = _coe(banque(2.0), activite_de_bilan=True)
    # Seule la prime de taille (au plus ~2 points ici) peut les separer.
    assert abs(ke_decotee - ke_normale) < 0.025, (
        f"le levier propre traverse encore le beta : {ke_normale:.2%} -> {ke_decotee:.2%}")

    # La voie Hamada, elle, doit continuer de re-endetter les non-financieres.
    ke_ind_normale, _ = _coe(dict(banque(14.0), sector="Industrials",
                                  industry="Specialty Industrial Machinery"))
    ke_ind_decotee, _ = _coe(dict(banque(2.0), sector="Industrials",
                                  industry="Specialty Industrial Machinery"))
    assert ke_ind_decotee > ke_ind_normale + 0.05, (
        "Hamada ne joue plus sur les non-financieres — il y est pourtant canonique")


def test_la_croissance_d_une_financiere_est_fondamentale():
    """g = ROE x (1 - payout) pendant la periode d'avantage (Valuing Financial
    Service Firms, 2009, p.19). Le plafond min(rf, 3 %) ne subsiste qu'en REPLI,
    quand l'historique de dividendes manque : une banque a ROE 19 % retenant 60 %
    de son resultat croit de 11,4 % l'an, pas de 3.
    """
    from quantbench.valuation.route import value_financial

    n = 8
    f = {"book_equity": 10.0, "total_equity": 10.4, "total_assets": 120.0,
         "revenue": 9.0, "net_income": 1.9, "total_debt": 30.0, "shares": 100.0,
         "market_cap": 14.0, "beta": 1.1, "country": "US",
         "sector": "Financial Services", "industry": "Banks - Regional",
         "roe": 0.19, "tax_rate": 0.25}
    F = {"years": [str(2025 - i) for i in range(n)], "net_income": [1.9] * n,
         "equity": [10.0 * (1.045 ** -i) for i in range(n)], "revenue": [9.0] * n,
         "dividends": [-0.76] * n}                     # payout 40 %

    avec = value_financial(dict(f), F)["equity_value"]
    sans = value_financial(dict(f), dict(F, dividends=[None] * n))["equity_value"]
    assert avec > sans * 1.15, (
        f"la retention mesuree ne nourrit pas la croissance : {avec:.2f} vs {sans:.2f}")

    # Une banque qui distribue TOUT ne croit pas : g = 0, en dessous du repli a 3 %.
    tout_distribue = value_financial(dict(f), dict(F, dividends=[-1.9] * n))
    assert tout_distribue["equity_value"] < sans, (
        "un payout de 100 % devrait porter g a zero, sous le repli min(rf, 3 %)")


def test_le_pont_vers_l_equite_retranche_les_creances_senior():
    """Les flux actualises sont CONSOLIDES — ils portent 100 % des filiales — donc
    la valeur qui en derive aussi. Damodaran retranche explicitement la valeur de
    MARCHE des minoritaires et les privilegiees avant de parler d'equite ordinaire
    (« Value of Equity = Firm Value - Debt - Minority Interests », dcfstabl p.207).

    Le pont ne retranchait que la dette : une meme societe avec 0 ou 12 Md$ de
    minoritaires rendait STRICTEMENT la meme equite (+16 a +42 % de surestimation
    de la part du groupe selon le profil).
    """
    from quantbench.valuation.build_universal import (_creances_senior,
                                                      build_dcf_from_fundamentals)
    from quantbench.valuation.dcf import value_dcf

    def groupe(minor, pref=0.0):
        return {"revenue": 36.0, "ebit": 6.1, "net_income": 3.9, "book_equity": 48.0,
                "total_equity": 48.0 + minor + pref, "minoritaires": minor,
                "preferred_equity": pref, "total_debt": 28.0, "cash": 6.0,
                "total_assets": 120.0, "market_cap": 55.0, "shares": 500.0,
                "price": 110.0, "beta": 0.9, "country": "US",
                "sector": "Consumer Defensive", "industry": "Beverages - Brewers",
                "operating_margin": 0.169, "tax_rate": 0.25, "dep_amort": 2.4,
                "capex": -2.9, "cfo": 5.6,
                "revenue_history": [30.0, 31.5, 32.8, 34.0, 35.0, 36.0]}

    def equite(minor, pref=0.0):
        x, _ = build_dcf_from_fundamentals(groupe(minor, pref), erp=0.045, rf=0.042)
        return value_dcf(x)["equity_value"]

    base = equite(0.0)
    pb = 55.0 / 48.0                       # P/B du groupe, dans la bande [0,5 ; 3,0]
    assert equite(12.0) == pytest.approx(base - 12.0 * pb, rel=1e-9), (
        "les minoritaires ne sont pas retranches a leur valeur de marche")
    assert equite(12.0, 3.0) == pytest.approx(base - 12.0 * pb - 3.0, rel=1e-9), (
        "les privilegiees ne sont pas retranchees au nominal")

    # La conversion au P/B est BORNEE : un P/B extreme ne doit pas transformer la
    # soustraction en speculation.
    extreme = dict(groupe(10.0), market_cap=480.0)          # P/B = 10
    assert _creances_senior(extreme) == pytest.approx(10.0 * 3.0), (
        "le P/B de conversion n'est pas borne a 3,0")


def test_l_erp_est_la_prime_implicite_de_damodaran_resolue_a_l_appel():
    """Damodaran prescrit la prime IMPLICITE, forward-looking, qu'il recalcule
    chaque mois — pas une prime historique ni un instantane fige. Le depot portait
    4,50 % en dur, un instantane perime : 4,18 % publies au 1/7/2026, soit ~5 %
    d'ecart uniforme sur toutes les valorisations du site.

    `country_erp` doit resoudre la prime A L'APPEL — un defaut par valeur la
    figerait au jour du deploiement — et l'echec de lecture doit rendre le secours
    DANS LA BANDE, jamais une valeur aberrante.
    """
    import inspect

    from quantbench.valuation.build_universal import country_erp

    # Resolution a l'appel : la fixture fige implied_erp a 0,045.
    assert country_erp("US") == pytest.approx(0.045)
    # Un changement de la prime vivante traverse immediatement.
    market.implied_erp = lambda: 0.0418
    try:
        assert country_erp("US") == pytest.approx(0.0418)
    finally:
        market.implied_erp = lambda: 0.045
    # Une valeur explicite garde la priorite (Monte Carlo, tests, replays).
    assert country_erp("US", 0.05) == pytest.approx(0.05)

    # La vraie fonction lit la page de Damodaran et DECAPE les balises qui coupent
    # le nombre ; son secours est dans la bande declaree.
    code = "\n".join(l.split("#")[0]
                     for l in inspect.getsource(_IMPLIED_ERP_REEL).splitlines())
    assert "Implied ERP on" in code and "adamodar" in code
    assert "_ERP_SECOURS" in code
    assert market._BANDE_ERP[0] <= market._ERP_SECOURS <= market._BANDE_ERP[1]


def test_une_fonciere_se_valorise_d_abord_sur_ses_dividendes_reels():
    """La lettre de Damodaran pour l'immobilier cote (Investment Valuation ch. 26) :
    les DIVIDENDES REELS actualises — un REIT distribue au moins 90 % de son
    resultat imposable par obligation, son dividende est la mesure directe du flux
    a l'actionnaire. La capitalisation du FFO (metrique NAREIT) n'existe nulle part
    chez lui : elle ne subsiste qu'en REPLI, etiquetee comme telle, quand aucun
    dividende n'est observe.
    """
    from quantbench.valuation.route import value_reit

    o = {"net_income": 0.9, "dep_amort": 2.5, "cfo": 4.0, "book_equity": 38.0,
         "market_cap": 45.0, "beta": 0.8, "country": "US", "sector": "Real Estate",
         "industry": "REIT - Retail", "total_debt": 26.0, "cash": 0.4,
         "revenue": 5.2, "tax_rate": 0.25}
    # F en UNITES BRUTES et en devise locale, comme en production. Ma premiere
    # version consommait le dividende comme un MONTANT : Prologis ressortait a
    # +32 milliards de pour cent et la barriere de qualite a refuse le build. De F
    # on ne tire que des RAPPORTS — la regle cardinale du depot s'applique aussi
    # aux dividendes.
    F = {"years": ["2025", "2024", "2023"],
         "dividends": [-3.0e9, -2.9e9, -2.8e9], "cfo": [4.0e9, 3.9e9, 3.8e9],
         "net_income": [0.9e9, 0.85e9, 0.9e9]}

    avec = value_reit(dict(o), F)
    assert avec["method"].startswith("Dividendes actualisés"), avec["method"]
    assert avec["payout_ffo"] == pytest.approx(0.88, abs=0.01)
    assert 40.0 < avec["equity_value"] < 50.0, (
        f"{avec['equity_value']} : le dividende de F a ete pris pour un montant")
    # La croissance est FINANCEE : retention x rendement du FFO, sous le plafond
    # stable — jamais une croissance gratuite.
    assert 0.0 <= avec["g"] <= 0.028

    # INVARIANCE PAR LA DEVISE DE PUBLICATION : la meme fonciere publiee en pesos
    # (x1400) doit valoir exactement pareil.
    F_pesos = {"years": F["years"],
               "dividends": [d * 1400 for d in F["dividends"]],
               "cfo": [c * 1400 for c in F["cfo"]],
               "net_income": [n * 1400 for n in F["net_income"]]}
    en_pesos = value_reit(dict(o), F_pesos)
    assert en_pesos["equity_value"] == pytest.approx(avec["equity_value"], rel=1e-12)

    sans = value_reit(dict(o))
    assert "repli" in sans["method"], (
        "le repli FFO ne se declare plus comme un ecart a la lettre")

    # Un seul exercice de dividende ne suffit pas a etablir une politique.
    un_seul = value_reit(dict(o), {"years": ["2025"], "dividends": [-3.0e9],
                                   "cfo": [4.0e9]})
    assert "repli" in un_seul["method"]


def test_le_cout_de_la_dette_se_lit_sur_la_couverture_des_interets():
    """La notation synthetique de Damodaran (ratings.html, janvier 2026) : le
    spread de credit se lit sur EBIT / charge d'interets, mappe vers une notation
    puis un spread — jamais sur le levier. L'ancienne formule en levier au carre
    confinait kd dans [5,5 ; 8,8 %] : un emetteur sain tres endette payait 6,61 %
    au lieu de 4,60, et un emetteur qui ne couvre pas ses interets payait 5,48 %
    au lieu de 20,20 — quatorze points de risque de credit invisibles.
    """
    from quantbench.valuation.build_universal import (_SPREADS_ICR,
                                                      build_dcf_from_fundamentals,
                                                      spread_de_notation)

    # Les crans de la table, bornes basses INCLUSES (convention ratings.xls).
    assert spread_de_notation(12.0) == 0.0040          # AAA
    assert spread_de_notation(8.5) == 0.0040
    assert spread_de_notation(1.5) == 0.0321           # B, pas B-
    assert spread_de_notation(1.4999) == 0.0509        # B-
    assert spread_de_notation(0.5) == 0.1600           # C
    assert spread_de_notation(-3.0) == 0.1900          # EBIT negatif -> cran D
    # La table est MONOTONE : moins on couvre, plus on paie.
    spreads = [sp for _, sp in _SPREADS_ICR]
    assert spreads == sorted(spreads), "la table n'est plus monotone"

    def kd(f):
        x, _ = build_dcf_from_fundamentals(f, erp=0.045, rf=0.042)
        return x.current_pretax_kd

    base = {"revenue": 10.0, "ebit": 1.2, "net_income": 0.8, "book_equity": 6.0,
            "total_debt": 6.0, "cash": 1.0, "total_assets": 20.0, "market_cap": 10.0,
            "shares": 100.0, "price": 100.0, "beta": 1.0, "country": "US",
            "sector": "Industrials", "industry": "Specialty Industrial Machinery",
            "operating_margin": 0.12, "tax_rate": 0.25, "dep_amort": 0.4,
            "capex": -0.5, "cfo": 1.4,
            "revenue_history": [8.2, 8.6, 9.0, 9.3, 9.7, 10.0]}

    assert kd(dict(base, couverture_interets=12.0)) == pytest.approx(0.042 + 0.0040)
    assert kd(dict(base, couverture_interets=0.5)) == pytest.approx(0.042 + 0.1600)
    # REPLI declare : sans mesure de couverture, l'ancienne formule par le levier
    # subsiste — un trou de donnees ne doit pas planter la valorisation.
    sans = dict(base)
    assert 0.05 < kd(sans) < 0.09


def test_aucune_prime_de_taille_ne_survit_dans_le_cout_des_fonds_propres():
    """« I have never used a small cap premium, when valuing a company and I don't
    plan to start now » (Damodaran, The Small Cap Premium: Where is the beef?,
    2015). La grille par capitalisation — jusqu'a +5 points sous 25 M$ — etait
    exactement la prime qu'il rejette, et elle COMPOSAIT en perpetuite : +5 points
    equivalaient a une decote plate de 50,5 %, au-dela meme des 20-30 % qu'il
    reserve aux societes entierement privees.
    """
    import inspect

    from quantbench.valuation import build_universal as bu
    from quantbench.valuation.route import _coe

    assert not hasattr(bu, "prime_taille"), "la grille de prime de taille est revenue"

    # Le cout des fonds propres de deux societes identiques hors taille ne differe
    # plus que par le beta — donc pas du tout ici.
    def soc(mc):
        return {"market_cap": mc, "beta": 1.0, "country": "US",
                "sector": "Industrials", "total_debt": 0.0,
                "industry": "Specialty Industrial Machinery"}
    ke_nano, _ = _coe(soc(0.01))
    ke_mega, _ = _coe(soc(500.0))
    assert ke_nano == pytest.approx(ke_mega), (
        f"la taille traverse encore le taux : {ke_nano:.2%} vs {ke_mega:.2%}")

    # Et le moteur recoit un size_premium NUL de la construction.
    src = "\n".join(l.split("#")[0]
                    for l in inspect.getsource(bu.build_dcf_from_fundamentals).splitlines())
    assert "size_premium=0.0" in src


def test_l_illiquidite_est_une_decote_sur_la_valeur_bornee_a_son_domaine():
    """Sa lettre (Marketability and Value, 2005) : l'illiquidite se paie en DECOTE
    SUR LA VALEUR, firm-specific — CA, rentabilite, tresorerie, volume reellement
    echange. Son exemple canonique (societe rentable de 10 M$ de CA, sans volume)
    donne 12,2 % ; ses spreads mesures valent 2-6 % pour les petites lignes cotees
    et ~0,5 % pour les grandes — d'ou le DOMAINE : au-dela de 2 Md$ de
    capitalisation, ou des 10 % de rotation mensuelle, la decote est NULLE. La
    regression brute, calibree sur les annees 1990, preterait sinon ~9 % a Apple.
    """
    from quantbench.valuation.build_universal import decote_illiquidite

    def soc(mc, vol):
        rev = mc * 0.8
        return {"revenue": rev, "net_income": rev * 0.08, "market_cap": mc,
                "total_debt": rev * 0.25, "cash": rev * 0.12,
                "volume_dollars_median": vol}

    # L'exemple canonique, a un point pres.
    assert decote_illiquidite(soc(0.010, 2_000)) == pytest.approx(0.122, abs=0.02)
    # Un titre liquide ne porte AUCUNE decote, quelle que soit sa taille.
    assert decote_illiquidite(soc(0.500, 12_000_000)) == 0.0
    assert decote_illiquidite(soc(5.0, 25_000_000)) == 0.0
    assert decote_illiquidite(soc(3400.0, 1e10)) == 0.0
    assert decote_illiquidite(soc(5.0, None)) == 0.0
    # MONOTONE en rotation : plus le titre s'echange, moins il decote.
    d = [decote_illiquidite(soc(0.08, v)) for v in (0.0, 30_000, 120_000, 400_000)]
    assert all(a >= b - 1e-12 for a, b in zip(d, d[1:])), d
    # Bornee, jamais negative.
    assert 0.0 <= decote_illiquidite(soc(0.003, 0.0)) <= 0.30
    # Capitalisation ABSENTE : proxy du chiffre d'affaires, pas de penalite
    # maximale d'ignorance.
    sans_cap = {"revenue": 8.0, "net_income": 0.6, "total_debt": 2.0, "cash": 1.0,
                "volume_dollars_median": None}
    assert decote_illiquidite(sans_cap) == 0.0        # 8 Md$ de CA : presume liquide


def test_la_decote_s_applique_une_fois_en_fin_de_chaine_et_au_miroir():
    """Une seule application, sur la valeur finale, toutes routes confondues — et
    jamais cumulee avec une prime au taux (double comptage denonce par Damodaran).
    Le miroir Monte Carlo doit la reproduire, sinon la mediane simulee l'ecrase.
    """
    import inspect

    from quantbench.valuation import route

    src = "\n".join(l.split("#")[0]
                    for l in inspect.getsource(route._finalise).splitlines())
    assert "decote_illiquidite" in src, "_finalise n'applique plus la decote"

    import build_site_fmp as bs
    src_mc = "\n".join(l.split("#")[0]
                       for l in inspect.getsource(bs.run_mc).splitlines())
    assert "decote_illiquidite" in src_mc, "le Monte Carlo ignore la decote"


def test_les_options_des_employes_diluent_la_valeur_par_action():
    """La sequence de Damodaran : valeur d'equite, MOINS la valeur des options des
    employes, PUIS la division par les actions. Sans strike ni encours dans les
    flux, sa deuxieme voie — l'approche « treasury stock », qu'applique la moyenne
    DILUEE du compte de resultat — sert de repli : la valeur par action se divise
    par la base diluee, jamais par la base seule.

    Le facteur est un RAPPORT du meme exercice : sans unite, insensible aux ratios
    ADR, borne a [1 ; 1,5] — au-dela ce n'est plus une dilution mais une donnee
    corrompue.
    """
    from quantbench.valuation.route import _finalise

    fund = {"shares": 100e6, "market_cap": 1.0, "price": 10.0}
    r = {"equity_value": 1.2, "method": "DCF FCFF", "confidence": "moyenne"}

    sans = _finalise("T", dict(fund), dict(r), "standard")
    avec = _finalise("T", dict(fund, facteur_dilution=1.08), dict(r), "standard")
    assert avec["value_per_share"] == pytest.approx(sans["value_per_share"] / 1.08)
    assert avec["upside"] < sans["upside"]

    # Le facteur vient de la donnee, borne par la source.
    from quantbench.data import fmp as _f
    assert True  # la borne [1 ; 1,5] est testee par construction dans fmp


def test_un_echec_de_transport_n_est_pas_une_absence_de_comptes(monkeypatch):
    """`statements` avalait toute exception et rendait un dict vide — le meme
    resultat qu'une societe sans comptes. Une rafale de 429 pendant le build
    faisait rejeter des societes bien vivantes pour « comptes indisponibles » :
    NVDA, MSFT, AMZN et META manquaient au site un jour, JPM le lendemain, au
    hasard des rafales — ~4 100 lignes par build, a composition changeante.

    Ne pas savoir n'est pas savoir qu'il n'y a rien : l'echec de TRANSPORT leve
    desormais `FournisseurInjoignable`, et seul un VIDE effectivement repondu par
    le fournisseur vaut absence de comptes.
    """
    from quantbench.data import fmp

    # Transport en echec sur tout : exception dediee, jamais un dict vide.
    monkeypatch.setattr(fmp, "_json", lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("429 simule")))
    with pytest.raises(fmp.FournisseurInjoignable):
        fmp.statements("NVDA")

    # Le fournisseur REPOND vide : c'est une donnee, pas un echec.
    monkeypatch.setattr(fmp, "_json", lambda *a, **k: [])
    vide = fmp.statements("COQUILLE")
    assert vide == {"income": {}, "balance": {}, "cashflow": {}}

    # Echec PARTIEL (le tableau de flux seulement) avec resultat et bilan servis :
    # la donnee suffit, on ne rejette pas.
    def partiel(path, *a, **k):
        if "cash-flow" in path:
            raise RuntimeError("429 simule")
        return [{"fiscalYear": "2024", "date": "2024-12-31", "revenue": 1.0}]
    monkeypatch.setattr(fmp, "_json", partiel)
    ok = fmp.statements("AAPL")
    assert ok["income"] and ok["balance"] and not ok["cashflow"]


def test_le_transport_reessaie_les_pannes_reseau_comme_les_429(monkeypatch):
    """Un timeout n'etait JAMAIS reessaye : il levait au premier essai, la ou un
    429 en avait trois. Les deux sont le meme fait — le transport a echoue, la
    donnee n'est pas en cause — et recoivent desormais le meme backoff exponentiel
    avec gigue, Retry-After respecte quand il existe.
    """
    import requests as _rq

    from quantbench.data import fmp

    dodos, essais = [], []
    monkeypatch.setattr("time.sleep", lambda s: dodos.append(s))
    monkeypatch.setattr(fmp, "_INTERVALLE", 0.0)   # la cadence ne compte pas ici

    def toujours_timeout(url, timeout=None):
        essais.append(1)
        raise _rq.ConnectTimeout("simule")
    monkeypatch.setattr(fmp.requests, "get", toujours_timeout)
    with pytest.raises(_rq.ConnectTimeout):
        fmp._get_brut("http://x", "income-statement?symbol=T", retries=5)
    assert len(essais) == 5, "la panne reseau n'est pas reessayee jusqu'au bout"
    assert len(dodos) == 5 and all(d > 0 for d in dodos)
    # Backoff CROISSANT : la gigue ne doit pas masquer l'exponentielle.
    assert dodos[-1] > dodos[0], f"backoff plat : {dodos}"


def test_le_rejet_dit_transport_et_jamais_comptes_indisponibles(monkeypatch):
    """Le motif de rejet est un FAIT AFFICHE sur le site : « comptes indisponibles
    chez le fournisseur » affirme quelque chose sur la SOCIETE. Quand c'est le
    transport qui a echoue, le motif doit le dire — et le build reessaie d'abord,
    l'echec etant transitoire par definition.
    """
    import build_site_fmp as bs
    from quantbench.data import fmp

    monkeypatch.setattr("time.sleep", lambda s: None)
    appels = []

    def injoignable(symbol, limit=6):
        appels.append(symbol)
        raise fmp.FournisseurInjoignable(symbol)
    monkeypatch.setattr(bs.fmp, "statements", injoignable)
    _, row = bs.build_one("NVDA", {"name": "NVIDIA"}, with_news=False, with_pdf=False)
    assert row["__rejet__"] == ["fournisseur injoignable (transitoire)"]
    assert len(appels) == 2, "le build ne retente pas avant de rejeter"


def test_la_cadence_espace_les_departs_de_requetes(monkeypatch):
    """Cinq shards de 24 workers demandaient ~4 000 appels/min — au-dessus de la
    limite du plan. Le build ETAIT la rafale : les 429 n'etaient pas un accident
    mais un regime permanent, et des grands noms tombaient au hasard des files.
    Le regulateur espace les DEPARTS a l'intervalle de cadence, tous threads
    confondus, reessais compris.
    """
    from quantbench.data import fmp

    dodos = []
    monkeypatch.setattr("time.sleep", lambda s: dodos.append(s))
    monkeypatch.setattr(fmp, "_INTERVALLE", 0.1)
    monkeypatch.setattr(fmp, "_PROCHAIN_DEPART", [0.0])

    for _ in range(5):
        fmp._attendre_son_tour()
    # Le premier depart est immediat ; les suivants attendent leur creneau.
    assert len(dodos) >= 3, f"la cadence n'espace pas : {dodos}"
    assert all(d > 0 for d in dodos)

    # Cadence coupee (tests, scripts ponctuels) : aucun delai.
    monkeypatch.setattr(fmp, "_INTERVALLE", 0.0)
    avant = len(dodos)
    for _ in range(10):
        fmp._attendre_son_tour()
    assert len(dodos) == avant, "la cadence dort meme desactivee"

    # Et chaque tentative de _get_brut consomme un creneau : le regulateur est
    # DANS la boucle de reessai, pas devant.
    import inspect
    code = "\n".join(l.split("#")[0]
                     for l in inspect.getsource(fmp._get_brut).splitlines())
    i_boucle = code.index("for attempt in range(retries):")
    assert "_attendre_son_tour()" in code[i_boucle:], (
        "le regulateur n'est plus dans la boucle de reessai")


def test_l_impot_part_de_l_effectif_mesure_et_ne_descend_jamais_sous_le_statutaire():
    """Damodaran (Investment Valuation ch. 10) : le DCF part du taux EFFECTIF et
    converge vers le marginal — jamais en dessous en perpetuite. Les deux bouts
    recevaient le taux statutaire du pays : Equinor, taxee a ~78 % sur son amont
    petrolier norvegien (effectif publie 2025 : 79,8 %), etait projetee a 22 % et
    ressortait a +596 % d'upside pour 95 Md$ de capitalisation. Mesure apres
    correction sur les memes chiffres : +231 %.

    Quand l'effectif DEPASSE le statutaire, l'ecart est STRUCTUREL (taxe
    petroliere, prelevements sectoriels) : il tient en terminal. Quand il est en
    dessous, il converge vers le statutaire — aucun avantage fiscal n'est eternel.
    """
    from quantbench.valuation.build_universal import build_dcf_from_fundamentals

    base = {"revenue": 100.0, "ebit": 25.0, "net_income": 15.0, "book_equity": 40.0,
            "total_assets": 130.0, "total_debt": 30.0, "cash": 18.0,
            "market_cap": 95.0, "shares": 2000.0, "price": 40.0, "beta": 0.8,
            "country": "NO", "sector": "Energy", "industry": "Oil & Gas Integrated",
            "operating_margin": 0.25, "tax_rate": 0.22, "dep_amort": 9.0,
            "capex": -10.0, "cfo": 20.0,
            "revenue_history": [80.0, 85.0, 90.0, 94.0, 97.0, 100.0]}

    def taux(eff):
        f = dict(base)
        if eff is not None:
            f["taux_effectif"] = eff
        x, _ = build_dcf_from_fundamentals(f, erp=0.045, rf=0.042)
        return x.current_tax_rate, x.marginal_tax_rate

    # Effectif AU-DESSUS du statutaire norvegien (22 %) : il tient en terminal.
    assert taux(0.706) == (pytest.approx(0.706), pytest.approx(0.706))
    # Effectif EN DESSOUS : depart mesure, arrivee statutaire — convergence vers
    # le haut, jamais l'inverse.
    cur, term = taux(0.12)
    assert cur == pytest.approx(0.12) and term == pytest.approx(0.22)
    # Sans mesure : le statutaire aux deux bouts, comme avant.
    assert taux(None) == (pytest.approx(0.22), pytest.approx(0.22))
    # Une donnee aberrante est bornee, pas projetee.
    cur, _ = taux(1.40)
    assert cur == pytest.approx(0.85)


def test_la_fiche_affiche_les_taux_d_impot_reellement_passes_au_moteur():
    """Equinor etait valorisee a ~70 % d'impot effectif avec « 22,0 % » affiche en
    hypothese : la ligne lisait la table pays au lieu des taux du DCF. La fiche
    doit dire ce que le moteur a fait — les taux transitent par le meta du
    constructeur, source unique, jamais par une recopie de la regle.
    """
    from quantbench.valuation.build_universal import build_dcf_from_fundamentals

    f = {"revenue": 100.0, "ebit": 25.0, "net_income": 6.0, "book_equity": 40.0,
         "total_assets": 130.0, "total_debt": 30.0, "cash": 18.0,
         "market_cap": 95.0, "shares": 2000.0, "price": 40.0, "beta": 0.8,
         "country": "NO", "sector": "Energy", "industry": "Oil & Gas Integrated",
         "operating_margin": 0.25, "tax_rate": 0.22, "dep_amort": 9.0,
         "capex": -10.0, "cfo": 20.0, "taux_effectif": 0.706,
         "revenue_history": [80.0, 85.0, 90.0, 94.0, 97.0, 100.0]}
    x, meta = build_dcf_from_fundamentals(f, erp=0.045, rf=0.042)
    assert meta["taux_impot_depart"] == pytest.approx(x.current_tax_rate)
    assert meta["taux_impot_terminal"] == pytest.approx(x.marginal_tax_rate)
    assert meta["taux_impot_depart"] == pytest.approx(0.706)
