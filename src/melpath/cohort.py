"""Download, clean, check and store the clinical and RNA cohorts.

Survival is measured from tissue collection, not diagnosis. Many TCGA melanomas were sampled
years after diagnosis; counting that interval as follow-up would credit patients with survival
time they had to complete before they could enter the cohort (immortal time bias).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .net import cached_json

CBIO = "https://www.cbioportal.org/api"
GDC = "https://api.gdc.cancer.gov"
DAYS_PER_MONTH = 365.25 / 12

# Fixed before modelling, from published melanoma/immuno-oncology biology. Never tuned on outcome.
SIGNATURES = {
    "ifn_gamma": ["IFNG", "STAT1", "IDO1", "CXCL9", "CXCL10", "HLA-DRA"],
    "t_cytotoxic": ["CD8A", "CD8B", "GZMA", "GZMB", "GZMK", "PRF1", "NKG7"],
    "b_cell_tls": ["CD19", "MS4A1", "CD79A", "CXCL13", "CCR7", "LAMP3"],
    "myeloid": ["CD68", "CD163", "CSF1R", "ITGAM", "FCGR3A"],
    "antigen_presentation": ["HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2"],
    "melanocytic": ["MITF", "TYR", "DCT", "MLANA", "PMEL", "SOX10"],
    "proliferation": ["MKI67", "TOP2A", "CCNB1", "BUB1", "AURKA", "BIRC5"],
    "stroma_tgfb": ["TGFB1", "COL1A1", "COL3A1", "FAP", "ACTA2", "POSTN"],
    "keratinocyte": ["KRT5", "KRT14", "KRT10", "KRT1", "FLG", "SPRR1B"],
}
GENES = sorted({g for v in SIGNATURES.values() for g in v})

DICTIONARY = {
    "patient_id": ("text", "Study patient barcode"),
    "site_code": ("text", "TCGA tissue source site; used for leave-site-out folds"),
    "age_at_sampling": ("years", "Age at diagnosis plus time to tissue collection"),
    "male": ("0/1", "Recorded sex is male"),
    "stage_ord": ("1-4", "AJCC stage at diagnosis, substages collapsed; stage 0 and I/II NOS missing"),
    "log_breslow": ("log1p mm", "Breslow thickness of the primary"),
    "ulcerated": ("0/1", "Primary tumor ulceration"),
    "metastatic_sample": ("0/1", "Profiled tissue is a metastasis rather than the primary"),
    "log_days_dx_to_sample": ("log1p days", "Diagnosis to tissue collection"),
    "days_dx_to_sample": ("days", "Diagnosis to tissue collection, untransformed"),
    "time": ("days", "Tissue collection to death or last contact"),
    "event": ("0/1", "Death from any cause"),
}


def _clinical(study: str, kind: str, raw: Path) -> pd.DataFrame:
    rows = cached_json(
        raw / f"{study}_{kind.lower()}.json", "GET", f"{CBIO}/studies/{study}/clinical-data",
        params={"clinicalDataType": kind, "pageSize": 1_000_000},
    )
    key = "patientId" if kind == "PATIENT" else "sampleId"
    d = pd.DataFrame(rows)
    wide = d.pivot(index=key, columns="clinicalAttributeId", values="value")
    if kind == "SAMPLE":
        wide["patientId"] = d.groupby(key)["patientId"].first()
    return wide


def _expression(study: str, profile: str, raw: Path) -> pd.DataFrame:
    genes = cached_json(raw / "genes.json", "POST", f"{CBIO}/genes/fetch",
                        params={"geneIdType": "HUGO_GENE_SYMBOL"}, json=GENES)
    ids = {g["entrezGeneId"]: g["hugoGeneSymbol"] for g in genes}
    missing = set(GENES) - set(ids.values())
    if missing:
        raise ValueError(f"genes not recognised: {missing}")
    rows = cached_json(
        raw / f"{study}_rna.json", "POST", f"{CBIO}/molecular-profiles/{study}_{profile}/molecular-data/fetch",
        json={"entrezGeneIds": list(ids), "sampleListId": f"{study}_all"},
    )
    d = pd.DataFrame(rows)
    d["gene"] = d["entrezGeneId"].map(ids)
    x = d.pivot_table(index="sampleId", columns="gene", values="value", aggfunc="first")
    return np.log2(x.astype(float).clip(lower=0) + 1)


def signature_scores(x: pd.DataFrame) -> pd.DataFrame:
    """Mean within-cohort z-score per signature. Uses expression only, never outcome."""
    z = (x - x.mean()) / x.std().replace(0, np.nan)
    return pd.DataFrame({f"sig_{k}": z.reindex(columns=v).mean(axis=1) for k, v in SIGNATURES.items()})


def parse_stage(s: pd.Series) -> pd.Series:
    """'Stage IIIC' -> 3. 'Stage 0' and 'I/II NOS' are ambiguous here and become missing."""
    m = s.str.extract(r"^Stage (IV|III|II|I)[ABCD]?$")[0]
    return m.map({"I": 1, "II": 2, "III": 3, "IV": 4}).astype(float)


def clean_tcga(p: pd.DataFrame, s: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Return modelling table and the exclusion flow [(step, patients remaining)]."""
    num = lambda c: pd.to_numeric(p[c], errors="coerce")
    d = pd.DataFrame(index=p.index)
    d.index.name = "patient_id"
    d["site_code"] = d.index.str.split("-").str[1]
    entry = num("SUBMITTED_TUMOR_DX_DAYS_TO")
    # Diagnosis is often dated from the report, days after the excision. Treat gaps of up to a
    # week as same-day; anything larger stays negative and fails check().
    entry = entry.mask(entry.between(-7, -1), 0)
    d["days_dx_to_sample"] = entry
    d["age_at_sampling"] = num("AGE") + entry / 365.25
    d["male"] = p["SEX"].str.lower().map({"male": 1.0, "female": 0.0})
    d["stage_ord"] = parse_stage(p["AJCC_PATHOLOGIC_TUMOR_STAGE"])
    d["log_breslow"] = np.log1p(num("BRESLOW_DEPTH"))
    d["ulcerated"] = p["PRIMARY_MELANOMA_TUMOR_ULCERATION"].map({"YES": 1.0, "NO": 0.0})
    # Patients with both tissues: the profiled sample is picked in build(); here, any metastasis.
    d["metastatic_sample"] = s.groupby("patientId")["SAMPLE_TYPE"].agg(
        lambda v: float((v == "Metastasis").any()))
    d["log_days_dx_to_sample"] = np.log1p(entry.clip(lower=0))
    d["time"] = num("OS_MONTHS") * DAYS_PER_MONTH - entry
    d["event"] = p["OS_STATUS"].str[0].map({"1": 1.0, "0": 0.0})

    flow = [("patients in source", len(d))]
    for name, keep in [
        ("vital status recorded", d["event"].notna()),
        ("follow-up and collection dates recorded", d["time"].notna()),
        ("alive and followed after tissue collection", d["time"] > 0),
    ]:
        d = d[keep.reindex(d.index)]
        flow.append((name, len(d)))
    return d, flow


def clean_dfci(p: pd.DataFrame) -> pd.DataFrame:
    """External anti-PD-1 cohort. Clock starts at treatment, so only the RNA model is tested."""
    d = pd.DataFrame(index=p.index)
    d.index.name = "patient_id"
    d["time"] = pd.to_numeric(p["OS_MONTHS"], errors="coerce") * DAYS_PER_MONTH
    d["event"] = p["OS_STATUS"].str[0].map({"1": 1.0, "0": 0.0})
    return d[(d["time"] > 0) & d["event"].notna()]


def slide_table(raw: Path) -> pd.DataFrame:
    q = {"op": "and", "content": [
        {"op": "=", "content": {"field": "cases.project.project_id", "value": "TCGA-SKCM"}},
        {"op": "=", "content": {"field": "experimental_strategy", "value": "Diagnostic Slide"}},
        {"op": "=", "content": {"field": "access", "value": "open"}}]}
    j = cached_json(raw / "gdc_slides.json", "POST", f"{GDC}/files", json={
        "filters": q, "size": 2000,
        "fields": "file_id,file_name,file_size,md5sum,cases.submitter_id,cases.samples.sample_type"})
    if j["data"]["pagination"]["total"] > len(j["data"]["hits"]):
        raise ValueError("slide listing truncated")
    return pd.DataFrame([{
        "slide_id": h["file_name"].split(".")[0], "patient_id": h["cases"][0]["submitter_id"],
        "file_id": h["file_id"], "file_name": h["file_name"], "file_size": h["file_size"],
        "md5": h["md5sum"], "slide_sample_type": h["cases"][0]["samples"][0]["sample_type"],
    } for h in j["data"]["hits"]]).sort_values("slide_id").reset_index(drop=True)


def check(d: pd.DataFrame, slides: pd.DataFrame, rna: pd.DataFrame) -> None:
    """Fail loudly if the tables break an assumption the models rely on."""
    problems = []
    if not d.index.is_unique:
        problems.append("duplicate patients")
    if not (d["time"] > 0).all() or not d["event"].isin([0, 1]).all():
        problems.append("invalid survival outcome")
    if (d["days_dx_to_sample"] < 0).any():
        problems.append("tissue collected before diagnosis")
    if not d["age_at_sampling"].dropna().between(10, 110).all():
        problems.append("implausible age")
    if not d["stage_ord"].dropna().isin([1, 2, 3, 4]).all():
        problems.append("invalid stage")
    if not slides["slide_id"].is_unique:
        problems.append("duplicate slides")
    if not rna.index.is_unique or not np.isfinite(rna.to_numpy()).all():
        problems.append("invalid RNA scores")
    if problems:
        raise ValueError("data checks failed: " + "; ".join(problems))


def build(data: Path) -> dict:
    """Build data/melpath.sqlite and return summary counts."""
    raw = data / "raw"
    p, s = _clinical("skcm_tcga", "PATIENT", raw), _clinical("skcm_tcga", "SAMPLE", raw)
    d, flow = clean_tcga(p, s)

    x = _expression("skcm_tcga", "rna_seq_v2_mrna", raw)
    x = x[x.index.isin(s.index)]
    # One RNA sample per patient; sorted barcodes put the primary (-01) before metastases (-06).
    x = x.sort_index()
    x = x[~x.index.str[:12].duplicated()]
    d.loc[d.index.isin(x.index.str[:12]), "metastatic_sample"] = pd.Series(
        (x.index.str[13:15] != "01").astype(float), index=x.index.str[:12])
    rna = signature_scores(x)
    rna.index = rna.index.str[:12]
    rna.index.name = "patient_id"
    rna = rna[rna.index.isin(d.index)].dropna()

    ep, es = _clinical("mel_dfci_2019", "PATIENT", raw), _clinical("mel_dfci_2019", "SAMPLE", raw)
    e = clean_dfci(ep)
    ex = _expression("mel_dfci_2019", "mrna_seq_tpm", raw)
    ers = signature_scores(ex)
    ers.index = es["patientId"].reindex(ers.index).to_numpy()
    ers.index.name = "patient_id"
    ers = ers[ers.index.isin(e.index)].dropna()

    slides = slide_table(raw)
    check(d, slides, rna)

    db = data / "melpath.sqlite"
    with sqlite3.connect(db) as con:
        d.to_sql("patients", con, if_exists="replace")
        rna.to_sql("rna_signatures", con, if_exists="replace")
        slides.to_sql("slides", con, if_exists="replace", index=False)
        e.join(ers, how="inner").to_sql("external_dfci", con, if_exists="replace")
        pd.DataFrame(flow, columns=["step", "patients"]).to_sql("cohort_flow", con, if_exists="replace", index=False)
        pd.DataFrame([(k, *v) for k, v in DICTIONARY.items()], columns=["column", "unit", "meaning"]
                     ).to_sql("data_dictionary", con, if_exists="replace", index=False)
    con.close()
    has = d.index.isin(slides["patient_id"])
    return {
        "flow": flow, "events": int(d["event"].sum()), "sites": d["site_code"].nunique(),
        "with_rna": len(rna), "with_slide": int(has.sum()),
        "with_all": int((has & d.index.isin(rna.index)).sum()),
        "external_n": int(e.index.isin(ers.index).sum()),
        "external_events": int(e.loc[e.index.isin(ers.index), "event"].sum()),
        "missing": d.isna().sum()[lambda v: v > 0].to_dict(),
        "median_days_dx_to_sample": float(d["days_dx_to_sample"].median()),
    }


def load(data: Path, table: str, index: str | None = "patient_id") -> pd.DataFrame:
    con = sqlite3.connect(data / "melpath.sqlite")
    try:
        return pd.read_sql(f"SELECT * FROM {table}", con, index_col=index)
    finally:
        con.close()
