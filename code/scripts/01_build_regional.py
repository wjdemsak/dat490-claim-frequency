"""Regional table for the 22 old French regions: 2012 car-commuting share (INSEE NAV2A) and 2012 household
income per inhabitant (Eurostat nama_10r_2hhinc). Source files are in data/external.
"""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
OUT = ROOT / "data" / "processed"

# freMTPL2freq region name -> (INSEE region code 2014, Eurostat NUTS-2 code, departments)
REGIONS = {
    "Ile-de-France": ("11", "FR10", ["75", "77", "78", "91", "92", "93", "94", "95"]),
    "Champagne-Ardenne": ("21", "FRF2", ["08", "10", "51", "52"]),
    "Picardie": ("22", "FRE2", ["02", "60", "80"]),
    "Haute-Normandie": ("23", "FRD2", ["27", "76"]),
    "Centre": ("24", "FRB0", ["18", "28", "36", "37", "41", "45"]),
    "Basse-Normandie": ("25", "FRD1", ["14", "50", "61"]),
    "Bourgogne": ("26", "FRC1", ["21", "58", "71", "89"]),
    "Nord-Pas-de-Calais": ("31", "FRE1", ["59", "62"]),
    "Lorraine": ("41", "FRF3", ["54", "55", "57", "88"]),
    "Alsace": ("42", "FRF1", ["67", "68"]),
    "Franche-Comte": ("43", "FRC2", ["25", "39", "70", "90"]),
    "Pays-de-la-Loire": ("52", "FRG0", ["44", "49", "53", "72", "85"]),
    "Bretagne": ("53", "FRH0", ["22", "29", "35", "56"]),
    "Poitou-Charentes": ("54", "FRI3", ["16", "17", "79", "86"]),
    "Aquitaine": ("72", "FRI1", ["24", "33", "40", "47", "64"]),
    "Midi-Pyrenees": ("73", "FRJ2", ["09", "12", "31", "32", "46", "65", "81", "82"]),
    "Limousin": ("74", "FRI2", ["19", "23", "87"]),
    "Rhone-Alpes": ("82", "FRK2", ["01", "07", "26", "38", "42", "69", "73", "74"]),
    "Auvergne": ("83", "FRK1", ["03", "15", "43", "63"]),
    "Languedoc-Roussillon": ("91", "FRJ1", ["11", "30", "34", "48", "66"]),
    "Provence-Alpes-Cotes-D'Azur": ("93", "FRL0", ["04", "05", "06", "13", "83", "84"]),
    "Corse": ("94", "FRM0", ["2A", "2B"]),
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# Car share = employed residents (15+) whose main mode is TRANS4 (car, truck, van) / all employed residents
# (TRANS1-5), summed over sex and place of work. A commune's department is the first two characters of CODGEO
# (2A/2B = Corsica).
def commuting() -> pd.DataFrame:
    zf = EXT / "BTX_TD_NAV2A_2012.zip"
    raw = io.BytesIO(zipfile.ZipFile(zf).read("BTX_TD_NAV2A_2012.xls"))
    com = pd.read_excel(raw, sheet_name="COM", header=10, engine="xlrd", dtype={"CODGEO": str})
    cells = [c for c in com.columns if str(c).startswith("ILTR")]
    assert len(cells) == 50, len(cells)                      # 5 places of work x 2 sexes x 5 modes
    com["dep"] = com["CODGEO"].str[:2]
    com = com[~com["dep"].eq("97")].copy()                   # overseas departments are not in freMTPL2freq
    dep2reg = {d: name for name, (_, _, deps) in REGIONS.items() for d in deps}
    missing = sorted(set(com["dep"]) - set(dep2reg))
    assert not missing, f"departments without a region: {missing}"
    assert set(dep2reg) == set(com["dep"]), "a mapped department has no communes"
    com["Region"] = com["dep"].map(dep2reg)
    car_cols = [c for c in cells if c.endswith("TRANS4")]
    com["car"] = com[car_cols].sum(axis=1)
    com["employed"] = com[cells].sum(axis=1)
    g = com.groupby("Region").agg(communes=("CODGEO", "size"), car_commuters_2012=("car", "sum"),
                                  employed_2012=("employed", "sum"))
    g["car_commute_share_2012"] = g["car_commuters_2012"] / g["employed_2012"]
    return g.reset_index()


def income() -> tuple[pd.DataFrame, dict]:
    p = EXT / "eurostat_nama_10r_2hhinc_2012_B6N_EUR_HAB_BAL.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["id"] == ["freq", "unit", "direct", "na_item", "geo", "time"]
    for dim, code in (("unit", "EUR_HAB"), ("direct", "BAL"), ("na_item", "B6N"), ("time", "2012")):
        assert list(d["dimension"][dim]["category"]["index"]) == [code], (dim, d["dimension"][dim])
    geo = d["dimension"]["geo"]["category"]
    rows = [{"nuts2_code": k, "nuts2_label": geo["label"][k], "income_2012_eur_per_inh": d["value"].get(str(i))}
            for k, i in geo["index"].items()]
    return pd.DataFrame(rows), {"label": d.get("label"), "updated": d.get("updated"), "source": d.get("source")}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reg = pd.DataFrame([{"Region": n, "insee_reg_code": c, "nuts2_code": nuts, "n_departments": len(deps)}
                        for n, (c, nuts, deps) in REGIONS.items()])
    assert reg["n_departments"].sum() == 96 and reg["Region"].nunique() == 22
    com = commuting()
    inc, inc_meta = income()
    out = reg.merge(com, on="Region", how="left", validate="1:1").merge(inc, on="nuts2_code", how="left", validate="1:1")
    assert out[["car_commute_share_2012", "income_2012_eur_per_inh"]].notna().all().all(), out
    freq_regions = set(pd.read_csv(ROOT / "data" / "raw" / "freMTPL2freq.csv", usecols=["Region"])["Region"])
    assert freq_regions == set(out["Region"]), freq_regions ^ set(out["Region"])
    out = out.sort_values("insee_reg_code")
    out.to_csv(OUT / "regional_external.csv", index=False)
    meta = {
        "built_by": "scripts/01_build_regional.py",
        "insee_nav2a": {"url": "https://www.insee.fr/fr/statistiques/fichier/2046666/BTX_TD_NAV2A_2012.zip",
                        "page": "https://www.insee.fr/fr/statistiques/2046666",
                        "title": "Deplacement domicile/travail en 2012 - NAV2A (RP2012, exploitation complementaire)",
                        "published": "2015-06-26", "geography": "communes, decoupage au 01/01/2014",
                        "downloaded": "2026-11-01", "sha256": sha256(EXT / "BTX_TD_NAV2A_2012.zip"),
                        "definition": "car share = TRANS4 (voiture, camion, fourgonnette) / TRANS1-5, all sexes and places of work",
                        "universe": "actifs de 15 ans ou plus ayant un emploi, counted at place of residence; RP2012 "
                                    "exploitation complementaire (weighted estimates, so counts are not whole numbers)",
                        "denominator_note": "includes TRANS1 'pas de transport' (works at home), so the share is of all "
                                            "employed residents, not only of commuters",
                        "sheet": "COM (ARM excluded: Paris/Lyon/Marseille arrondissements duplicate the city rows)",
                        "excluded": "overseas departments 97x (112 communes)"},
        "eurostat_income": {"url": "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/nama_10r_2hhinc"
                                   "?format=JSON&lang=EN&unit=EUR_HAB&na_item=B6N&direct=BAL&time=2012",
                            "doi": "https://doi.org/10.2908/nama_10r_2hhinc", "dataset_updated": inc_meta["updated"],
                            "downloaded": "2026-11-01",
                            "sha256": sha256(EXT / "eurostat_nama_10r_2hhinc_2012_B6N_EUR_HAB_BAL.json"),
                            "definition": "net disposable income of households (B6N), EUR per inhabitant, balance, 2012",
                            "notes": "current NUTS-2 codes/labels (e.g. FRB0 'Centre - Val de Loire'); values rounded to "
                                     "EUR 100, so the 22 regions take 13 distinct values"},
        "regions": int(len(out)),
    }
    (OUT / "regional_external_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(out[["Region", "insee_reg_code", "nuts2_code", "communes", "employed_2012", "car_commute_share_2012",
               "income_2012_eur_per_inh"]].to_string(index=False))


if __name__ == "__main__":
    main()
