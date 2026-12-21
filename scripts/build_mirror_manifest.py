"""List the TCGA-SKCM diagnostic and CPTAC-CM slides mirrored by the NCI Imaging Data Commons (CC BY).

Run once:  uv run --no-project --python 3.12 --with idc-index python scripts/build_mirror_manifest.py
"""
import glob
import importlib.util
from pathlib import Path

import duckdb

root = Path(importlib.util.find_spec("idc_index_data").origin).parent
index = glob.glob(f"{root.as_posix()}/**/idc_index.parquet", recursive=True)[0].replace("\\", "/")
out = Path("data/raw/idc_slides.csv")
duckdb.sql(f"""copy (select PatientID as patient_id, SeriesDescription as description,
    series_aws_url as url from read_parquet('{index}')
    where collection_id = 'tcga_skcm' and SeriesDescription like 'FFPE%DX%' order by 1, 2, 3)
    to '{out.as_posix()}' (header)""")
print(sum(1 for _ in out.open()) - 1, "TCGA series")
out = Path("data/raw/idc_cptac_slides.csv")
duckdb.sql(f"""copy (select PatientID as patient_id, SeriesDescription as description,
    series_aws_url as url from read_parquet('{index}')
    where collection_id = 'cptac_cm' and Modality = 'SM' and SeriesDescription != 'HE normal'
    order by 1, 2 desc, 3) to '{out.as_posix()}' (header)""")
print(sum(1 for _ in out.open()) - 1, "CPTAC series")
