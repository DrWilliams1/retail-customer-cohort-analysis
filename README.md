# Retail Customer Cohorts and Revenue Quality

A Spark SQL business analytics project using **all 541,909 real UCI Online Retail invoice lines**. It asks which first-observed customer cohorts return, how positive invoice value is concentrated among repeat purchasers, and how data quality changes the reporting story.

**[Open the executed notebook](Retail_Customer_Cohorts_Databricks.ipynb).** No Databricks account is needed to view it or reproduce the analysis locally. [Databricks source format](Retail_Customer_Cohorts_Databricks.py) is also provided.

![Customer cohort retention](results/cohort_retention.png)

## Measured findings

The business comparisons use **12 complete observed months, December 2010–November 2011**. The final partial December is excluded. All source rows remain available for auditing.

| Measure | Recorded result |
|---|---:|
| Source invoice lines | 541,909 |
| Complete-month positive invoice value | £10,027,891.86 |
| Complete-month cancellation-credit magnitude | £691,687.82 |
| Positive invoice value with an identified customer | 83.70% |
| Identified customers in complete months | 4,297 |
| Next-month active customers, January–October cohorts | 616 / 3,089 (19.94%) |
| Customers with at least two positive invoices | 64.21% |
| Share of identified positive invoice value from those repeat customers | 92.47% |
| Positive invoice value decrease under exact-row deduplication | 0.235% |

These are historical descriptive results. Invoice value is not profit or recognized accounting revenue. Repeat-purchaser concentration does not establish that a retention campaign will generate incremental revenue.

## Experiment and measurement decisions

The primary analysis retains all source records. Identical eight-column rows may be ingestion duplicates or legitimate repeated line items, so a separate deduplicated sensitivity analysis measures the difference. There are **5,268 duplicate copies beyond first occurrences**, **135,080 missing customer IDs**, and **1,454 missing descriptions** in the full file. The actual file contradicts the UCI landing page's no-missing-values flag; this project reports measured checks.

Spark SQL assigns every line to an exclusive class: positive sale, cancellation credit, other negative quantity, non-positive price, or other zero/cancellation record. `DECIMAL` amounts reconcile to a separate Python Decimal calculation. Unidentified positive purchases contribute to aggregate invoice value but not customer denominators. All countries and stock codes are retained, including service/postage codes.

A cohort is the **first observed positive purchase month**, not proven customer acquisition. Its original customer count remains the denominator at every age. A customer can skip a month and return; this is periodic retention, not continuous survival. Month 0 is 100% by construction. Unobserved future months stay missing, not zero. January–October cohorts contribute to the month-1 summary; the initial December 2010 cohort is excluded from that comparison because prior customer history is unknown.

RFM describes recency, distinct-invoice frequency and positive invoice value at **December 1, 2011**. Older customers have longer to accumulate invoices. These are observed-window descriptors, not lifetime value or churn predictions. Only group summaries are exported.

## Business application

Use equal-age cohorts to select onboarding or re-engagement ideas for a controlled experiment. Use the quality reconciliation to resolve missing IDs, credit conventions and duplicate ingestion with the business owner. Before marketing spend, obtain acquisition dates, campaign exposure, contact permissions, refund links and margins, then evaluate incremental contribution margin against a holdout group.

The snapshot is from one historical UK gift retailer with wholesale customers. It cannot establish current behavior, causal campaign effects or why a customer stopped buying. Missing identifiers limit the customer view. Cancellation records cannot reliably be linked to original sales; their magnitude is not a product-return rate.

## Run locally without Databricks

The full normalized public dataset is bundled as `data/online_retail.csv.gz` (about 7.6 MB), so a clone can run offline after dependencies are installed. Use **Python 3.12 and Java 17 or newer**; validation used Java 21 and local Spark 4.0.1.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
python run_local.py
```

On Windows, use `.venv\Scripts\activate`. Each run executes the notebook in order and writes a fresh executed notebook and results under `artifacts/local_<timestamp>/`. Committed evidence is not overwritten. No GPU, API key or paid account is required.

## Optional Databricks use

Import `Retail_Customer_Cohorts_Databricks.ipynb` into Workspace and attach existing notebook compute. Add `pandas`, `numpy`, `matplotlib` and `openpyxl` to the notebook Environment if needed. **Do not install local requirements or PySpark into Databricks.**

Set `DATA_FILE` in the setup cell to the absolute path of the bundled compressed CSV in a Git folder, Workspace file or Unity Catalog Volume. If the file is absent, the notebook downloads and verifies the official UCI workbook archive. Network policies may block that fallback; uploading the bundled file avoids the dependency. The notebook uses Databricks' built-in `spark` session and session temporary views, with no default table or service writes. Optional `OUTPUT_BASE` can point to an existing writable directory for durable outputs; otherwise outputs use temporary driver storage.

Driver parsing is a deliberate choice for this bounded 541k-row teaching dataset. Spark performs the SQL analytics, but this is not a distributed-ingestion benchmark. Production-scale sources should land in governed storage and be read directly with Spark.

## Validation and files

All **9 code cells** were executed locally. **15 assertions/check groups** cover source fingerprints, row counts, precision, duplicate counts, monetary reconciliation, cohort denominators and censoring, RFM totals, and duplicate-policy invariance. `validation.json` records the environment and execution scope. **Databricks workspace execution has not been performed.**

- `Retail_Customer_Cohorts_Databricks.ipynb`: executed notebook, explanations and charts.
- `Retail_Customer_Cohorts_Databricks.py`: equivalent Databricks source notebook.
- `data/`: full converted dataset and source fingerprints; no sampling.
- `results/`: measured aggregates, 144 cohort/age rows with observation flags, charts, configuration and environment.
- `run_local.py`, `requirements-local.txt`: reproducible local entry point.
- `DATA_ATTRIBUTION.md`, `SHA256SUMS.json`: licensing, conversion details and file fingerprints.

## Sources and license

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. [DOI:10.24432/C5BW33](https://doi.org/10.24432/C5BW33). [Official dataset](https://archive.ics.uci.edu/dataset/352/online+retail). The source workbook was converted to compressed CSV without filtering rows. Dataset and derived data tables retain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) attribution. Project code uses the [MIT License](LICENSE).

[Databricks import/export](https://docs.databricks.com/aws/en/notebooks/notebook-export-import) · [Serverless dependencies](https://docs.databricks.com/aws/en/compute/serverless/dependencies) · [Serverless limitations](https://docs.databricks.com/aws/en/compute/serverless/limitations)
