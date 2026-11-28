# Databricks notebook source

# COMMAND ----------

# MAGIC %md
# MAGIC # Retail Customer Cohorts and Revenue Quality
# MAGIC 
# MAGIC **Business question:** Which first-observed customer cohorts return, how much positive invoice value comes from repeat buyers, and how do missing identifiers, credits and ambiguous duplicates affect the story?
# MAGIC 
# MAGIC This project uses all **541,909 real invoice lines** from UCI Online Retail, a UK non-store retailer selling gift items, including wholesale customers. It demonstrates explicit-schema Spark ingestion, SQL reconciliation, fixed-denominator cohort analysis and descriptive RFM summaries. It does not train a predictive model or claim a causal marketing effect.
# MAGIC 
# MAGIC The saved outputs were executed locally with Apache Spark. The notebook is Databricks-compatible; it has not been executed in a Databricks workspace.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Run the project
# MAGIC 
# MAGIC No Databricks account is needed to read the executed notebook on GitHub or use `python run_local.py` locally. See the README for the tested Python/Java environment.
# MAGIC 
# MAGIC In Databricks, import this `.ipynb` and attach existing compute. The notebook uses the provided `spark` session. Add `pandas`, `numpy`, `matplotlib`, and `openpyxl` to the notebook Environment if absent; **do not install PySpark into Databricks**. Set `DATA_FILE` to an absolute path to the bundled `data/online_retail.csv.gz` in a Git folder, Workspace file or Unity Catalog Volume. If the bundle is absent, the notebook downloads the official UCI archive, verifies its SHA-256, and reads the workbook. Workspace network policies may block that fallback; use the bundled file in that case.
# MAGIC 
# MAGIC Default outputs use a fresh temporary directory. No persistent tables, credentials, paid services or model downloads are required. Change `OUTPUT_BASE` only to an existing directory you can write.

# COMMAND ----------

import gzip, hashlib, io, json, platform, tempfile, zipfile
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import display
from pyspark.sql import functions as F

if 'spark' not in globals():
    raise RuntimeError('Use existing Databricks compute, or run python run_local.py locally.')
DATA_FILE = globals().get('DATA_FILE_OVERRIDE', '')  # Optional absolute path to online_retail.csv.gz
OUTPUT_BASE = ''  # Optional existing absolute writable directory
COMPLETE_END = '2011-12-01'  # Final partial December is excluded from complete-month comparisons.
DATASET_URL = 'https://archive.ics.uci.edu/static/public/352/online+retail.zip'
ZIP_SHA256 = 'f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b'
XLSX_SHA256 = '43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d'
CSV_SHA256 = '959c8b3847939247e4007cbbd6dfcf3fdc78bc8236a08eba94565e15679914d8'
CSV_GZ_SHA256 = '1d0e61924302c7466159960b84b28ad2ce54ef493dea9ce3a2dd6f28596c8e70'

environment = {'python': platform.python_version(), 'pandas': pd.__version__,
               'numpy': np.__version__, 'matplotlib': matplotlib.__version__, 'spark': spark.version}
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})
if OUTPUT_BASE:
    base = Path(OUTPUT_BASE)
    if not base.is_absolute() or not base.is_dir():
        raise ValueError('OUTPUT_BASE must be an existing absolute directory.')
    output_dir = Path(tempfile.mkdtemp(prefix='retail_cohorts_', dir=str(base)))
else:
    output_dir = Path(tempfile.mkdtemp(prefix='retail_cohorts_'))
print(environment)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Verify and load the full public snapshot
# MAGIC 
# MAGIC The bundled CSV is a format conversion of the original workbook: all rows, all eight columns and source row order are retained. Dates use an unambiguous timestamp string; missing fields remain missing. It is not a sample. The workbook, archive and CSV hashes are documented in `data/provenance.json`.
# MAGIC 
# MAGIC The UCI landing page marks missing values as absent. We measure the actual file instead: missing customer identifiers and descriptions are part of this analysis. Customer IDs identify public pseudonymous records; they do not establish a real person's identity.

# COMMAND ----------

candidate = Path(DATA_FILE) if DATA_FILE else Path.cwd() / 'data' / 'online_retail.csv.gz'
if candidate.is_file():
    packed = candidate.read_bytes()
    assert hashlib.sha256(packed).hexdigest() == CSV_GZ_SHA256, 'Bundled file checksum mismatch.'
    csv_bytes = gzip.decompress(packed)
    assert hashlib.sha256(csv_bytes).hexdigest() == CSV_SHA256
    data_route = 'bundled normalized CSV'
else:
    print('Downloading the official UCI archive (about 23 MB); this is source data, not training.')
    with urlopen(DATASET_URL, timeout=120) as response:
        archive_bytes = response.read()
    assert hashlib.sha256(archive_bytes).hexdigest() == ZIP_SHA256, 'UCI archive changed; review before continuing.'
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        workbook = archive.read('Online Retail.xlsx')
    assert hashlib.sha256(workbook).hexdigest() == XLSX_SHA256
    source = pd.read_excel(io.BytesIO(workbook), dtype={'InvoiceNo':'string','StockCode':'string',
                          'Description':'string','CustomerID':'Int64','Country':'string'})
    source['InvoiceDate'] = source['InvoiceDate'].dt.strftime('%Y-%m-%d %H:%M:%S')
    csv_bytes = source.to_csv(index=False, lineterminator='\n').encode('utf-8')
    assert hashlib.sha256(csv_bytes).hexdigest() == CSV_SHA256, 'Conversion changed; use the bundled CSV.'
    data_route = 'verified original UCI workbook'
raw = pd.read_csv(io.BytesIO(csv_bytes), dtype='string', keep_default_na=False)
expected_columns = ['InvoiceNo','StockCode','Description','Quantity','InvoiceDate','UnitPrice','CustomerID','Country']
assert list(raw.columns) == expected_columns and len(raw) == 541909
assert raw['InvoiceDate'].str.match(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$').all()
assert raw['Quantity'].str.match(r'^-?\d+$').all()
assert raw['UnitPrice'].map(lambda x: Decimal(x) == Decimal(x).quantize(Decimal('0.0001'))).all()
raw_duplicates = int(raw.duplicated().sum())
print('Data route:', data_route)
print('Rows:', len(raw), '| Columns:', len(raw.columns))
print('Observed range:', raw['InvoiceDate'].min(), 'through', raw['InvoiceDate'].max())
print('Missing customer IDs:', int(raw['CustomerID'].eq('').sum()))
print('Missing descriptions:', int(raw['Description'].eq('').sum()))
print('Exact duplicate rows beyond first occurrence:', raw_duplicates)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Define a transaction contract before reporting KPIs
# MAGIC 
# MAGIC We keep exact duplicate rows in the primary analysis: without a trustworthy invoice-line key, identical rows may be repeated purchases or ingestion duplicates. A deduplicated sensitivity check quantifies the difference.
# MAGIC 
# MAGIC Each row gets exactly one class. **Positive sales** require a positive quantity, positive price, and no cancellation prefix. **Cancellation credits** have a `C` invoice prefix, negative quantity and positive price. Other negative quantities and non-positive prices are reported separately. Credits are not linked to original sales and may represent adjustments; they are not a measured product-return rate.
# MAGIC 
# MAGIC Amounts use `DECIMAL` with four fractional digits to retain source precision. They are invoice-value proxies in sterling, not profit or recognized accounting revenue. Taxes, fulfillment costs, payments and reliable cancellation matching are not supplied. All country markets and all stock codes are retained, including service/postage codes.

# COMMAND ----------

# String fields preserve identifiers and source clock labels. No timezone conversion is inferred.
records = [tuple(str(x) if str(x) != '' else None for x in row) for row in raw.itertuples(index=False, name=None)]
schema = ', '.join(f'`{name}` STRING' for name in expected_columns)
raw_spark = spark.createDataFrame(records, schema=schema)
raw_spark.createOrReplaceTempView('retail_raw')
lines = spark.sql("""
SELECT *,
  CASE WHEN price <= 0 THEN 'non_positive_price'
       WHEN is_cancellation AND quantity < 0 THEN 'cancellation_credit'
       WHEN NOT is_cancellation AND quantity > 0 THEN 'positive_sale'
       WHEN NOT is_cancellation AND quantity < 0 THEN 'other_negative_quantity'
       ELSE 'other_zero_or_cancellation' END AS row_class,
  CAST(price * quantity AS DECIMAL(24,4)) AS line_value
FROM (
 SELECT InvoiceNo AS invoice_no, StockCode AS stock_code, Description AS description,
        CAST(Quantity AS BIGINT) AS quantity, InvoiceDate AS invoice_clock,
        CAST(SUBSTRING(InvoiceDate,1,10) AS DATE) AS invoice_day,
        TRUNC(CAST(SUBSTRING(InvoiceDate,1,10) AS DATE), 'month') AS invoice_month,
        CAST(UnitPrice AS DECIMAL(18,4)) AS price,
        CustomerID AS customer_id, Country AS country,
        UPPER(InvoiceNo) LIKE 'C%' AS is_cancellation
 FROM retail_raw
)
""")
lines.createOrReplaceTempView('retail_lines')
quality = spark.sql("""
SELECT row_class, COUNT(*) AS n_rows, SUM(line_value) AS signed_invoice_value_gbp,
       SUM(CASE WHEN customer_id IS NULL THEN 1 ELSE 0 END) AS missing_customer_rows
FROM retail_lines GROUP BY row_class ORDER BY n_rows DESC
""").toPandas()
assert int(quality.n_rows.sum()) == len(raw)
invalid = lines.filter(F.col('price').isNull() | F.col('quantity').isNull() | F.col('invoice_day').isNull()).count()
assert invalid == 0
assert raw_spark.count() == len(raw)
assert raw_spark.dropDuplicates(expected_columns).count() == len(raw) - raw_duplicates
pandas_signed = sum(Decimal(p) * int(q) for p,q in zip(raw.UnitPrice,raw.Quantity))
assert sum(quality.signed_invoice_value_gbp) == pandas_signed
print('Exclusive row classes; amounts are signed, not matched return amounts:')
display(quality)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Build monthly sales and credit reconciliation
# MAGIC 
# MAGIC Aggregate positive sales include rows with missing customer IDs. Excluding those rows would understate the transaction value of the business. Customer analyses later use only identified positive purchases and report their coverage.
# MAGIC 
# MAGIC The month beginning December 1, 2011 is only partially observed. It is excluded from monthly trend and cohort comparisons. `positive_sales_less_credits_gbp` is an arithmetic reporting measure, not accounting net revenue.

# COMMAND ----------

monthly = spark.sql(f"""
SELECT invoice_month,
 SUM(CASE WHEN row_class='positive_sale' THEN line_value ELSE 0 END) AS positive_sales_gbp,
 -SUM(CASE WHEN row_class='cancellation_credit' THEN line_value ELSE 0 END) AS cancellation_credit_gbp,
 SUM(CASE WHEN row_class='other_negative_quantity' THEN line_value ELSE 0 END) AS other_negative_value_gbp,
 COUNT(DISTINCT CASE WHEN row_class='positive_sale' THEN invoice_no END) AS positive_invoices,
 COUNT(DISTINCT CASE WHEN row_class='positive_sale' THEN customer_id END) AS identified_buyers,
 SUM(CASE WHEN row_class='positive_sale' AND customer_id IS NOT NULL THEN line_value ELSE 0 END) AS identified_sales_gbp
FROM retail_lines WHERE invoice_day < DATE '{COMPLETE_END}'
GROUP BY invoice_month ORDER BY invoice_month
""").toPandas()
for name in monthly.columns:
    if name.endswith('_gbp'):
        monthly[name] = monthly[name].map(float)
monthly['positive_sales_less_credits_gbp'] = monthly.positive_sales_gbp - monthly.cancellation_credit_gbp
monthly['identified_sales_share'] = monthly.identified_sales_gbp / monthly.positive_sales_gbp
assert len(monthly) == 12 and str(monthly.invoice_month.max()) == '2011-11-01'
display(monthly.round(3))
fig, ax = plt.subplots(figsize=(11,4.4))
x = np.arange(len(monthly))
ax.bar(x, monthly.positive_sales_gbp / 1000, color='#197278', label='Positive sales')
ax.bar(x, -monthly.cancellation_credit_gbp / 1000, color='#c44536', label='Cancellation credit magnitude')
ax.set_xticks(x, [str(v)[:7] for v in monthly.invoice_month], rotation=45, ha='right')
ax.set_ylabel('Invoice value (£ thousands)')
ax.set_title('Complete observed months: positive sales and cancellation credits')
ax.axhline(0, color='black', lw=.7); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(output_dir/'monthly_invoice_values.png',dpi=160,bbox_inches='tight'); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Assign first-observed purchase cohorts
# MAGIC 
# MAGIC A customer's cohort is the calendar month of their earliest **observed positive purchase**. It is not proven acquisition: the extract starts in December 2010 and may omit earlier relationships. The first cohort is especially left-censored.
# MAGIC 
# MAGIC For each cohort and age, the denominator stays equal to the number of identified customers in that cohort. A buyer is active if they place at least one positive purchase in that calendar month. They can return after an inactive month, so this is periodic retention, not continuous survival. Month 0 is 100% by construction. Credit-only activity is not a purchase.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TEMP VIEW retail_purchases AS
SELECT * FROM retail_lines
WHERE row_class='positive_sale' AND customer_id IS NOT NULL
  AND invoice_day < DATE '{COMPLETE_END}'
""")
spark.sql("""
CREATE OR REPLACE TEMP VIEW retail_customer_cohorts AS
SELECT customer_id, MIN(invoice_month) AS cohort_month
FROM retail_purchases GROUP BY customer_id
""")
cohort_sizes = spark.sql("""
SELECT cohort_month, COUNT(*) AS cohort_customers FROM retail_customer_cohorts
GROUP BY cohort_month ORDER BY cohort_month
""").toPandas()
activity = spark.sql("""
SELECT c.cohort_month, p.invoice_month,
 CAST(MONTHS_BETWEEN(p.invoice_month,c.cohort_month) AS INT) AS month_age,
 COUNT(DISTINCT p.customer_id) AS active_customers,
 SUM(p.line_value) AS positive_sales_gbp
FROM retail_purchases p JOIN retail_customer_cohorts c ON p.customer_id=c.customer_id
GROUP BY c.cohort_month,p.invoice_month ORDER BY c.cohort_month,p.invoice_month
""").toPandas()
activity['positive_sales_gbp'] = activity.positive_sales_gbp.map(float)
cohort_rows=[]
active_lookup={(str(r.cohort_month),int(r.month_age)):r for r in activity.itertuples()}
for row in cohort_sizes.itertuples():
    start=pd.Timestamp(row.cohort_month)
    for age in range(12):
        month=start+pd.DateOffset(months=age)
        observed=month < pd.Timestamp(COMPLETE_END)
        active=active_lookup.get((str(row.cohort_month),age))
        n=(int(active.active_customers) if active is not None else 0) if observed else np.nan
        cohort_rows.append({'cohort_month':start.strftime('%Y-%m'), 'month_age':age,
            'calendar_month':month.strftime('%Y-%m'),'cohort_customers':int(row.cohort_customers),
            'fully_observed':observed,'active_customers':n,
            'retention_rate':n/int(row.cohort_customers) if observed else np.nan})
cohorts=pd.DataFrame(cohort_rows)
assert cohorts.loc[cohorts.month_age.eq(0),'retention_rate'].eq(1).all()
assert cohorts.loc[cohorts.fully_observed,'retention_rate'].between(0,1).all()
assert cohorts.loc[~cohorts.fully_observed,'retention_rate'].isna().all()
retention=cohorts.pivot(index='cohort_month',columns='month_age',values='retention_rate')
display((retention*100).round(1).rename_axis(columns='Months since first observed purchase (%)'))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Compare cohorts only at a common observed age
# MAGIC 
# MAGIC The heatmap leaves unobserved cells blank. For a month-1 summary, only cohorts with a complete next calendar month enter the denominator; December 2010 is excluded from this comparative summary because of initial left-censoring. Weighting by cohort size answers the customer-level question; an unweighted average would answer an average-cohort question.

# COMMAND ----------

fig, ax=plt.subplots(figsize=(11,6))
cmap=plt.get_cmap('YlGnBu').copy(); cmap.set_bad('#eceff1')
im=ax.imshow(np.ma.masked_invalid(retention.to_numpy()),vmin=0,vmax=1,cmap=cmap,aspect='auto')
ax.set_xticks(range(12),range(12)); ax.set_yticks(range(len(retention)),retention.index)
for y in range(len(retention)):
    for x in range(12):
        value=retention.iloc[y,x]
        if pd.notna(value): ax.text(x,y,f'{value:.0%}',ha='center',va='center',fontsize=8,color='white' if value>.55 else '#15343b')
ax.set_xlabel('Months since first observed purchase'); ax.set_ylabel('First-observed cohort')
ax.set_title('Periodic customer retention | gray cells are not yet fully observed')
fig.colorbar(im,ax=ax,label='Share of original cohort active')
fig.tight_layout(); fig.savefig(output_dir/'cohort_retention.png',dpi=160,bbox_inches='tight'); plt.show()
m1=cohorts[(cohorts.month_age==1)&cohorts.fully_observed&(cohorts.cohort_month>'2010-12')].copy()
month1_weighted=float(m1.active_customers.sum()/m1.cohort_customers.sum())
print(f'January–October 2011 cohorts: {int(m1.active_customers.sum()):,} / {int(m1.cohort_customers.sum()):,} customers active next month ({month1_weighted:.2%}).')
display(m1[['cohort_month','cohort_customers','active_customers','retention_rate']].round(4))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Describe purchase frequency and RFM at one fixed snapshot
# MAGIC 
# MAGIC The snapshot is December 1, 2011. Recency counts calendar days since the last observed positive purchase; frequency counts distinct positive invoices; monetary value sums positive invoice value. These are observed-window descriptors, not lifetime value or churn labels. Older cohorts have more time to accumulate invoices, so frequency groups should not be interpreted as fair rankings across tenures.
# MAGIC 
# MAGIC The export contains group summaries, not customer-level ID lists. Before any campaign, define contact permissions, treatment costs, and a randomized comparison to determine incremental impact.

# COMMAND ----------

rfm = spark.sql(f"""
SELECT customer_id, DATEDIFF(DATE '{COMPLETE_END}', MAX(invoice_day)) AS recency_days,
       COUNT(DISTINCT invoice_no) AS frequency_invoices,
       SUM(line_value) AS positive_sales_gbp,
       MIN(invoice_day) AS first_observed_day
FROM retail_purchases GROUP BY customer_id
""")
rfm.createOrReplaceTempView('retail_rfm')
frequency_summary = spark.sql("""
SELECT CASE WHEN frequency_invoices=1 THEN '1 invoice'
            WHEN frequency_invoices BETWEEN 2 AND 3 THEN '2–3 invoices'
            WHEN frequency_invoices BETWEEN 4 AND 9 THEN '4–9 invoices'
            ELSE '10+ invoices' END AS frequency_group,
 COUNT(*) AS customers, SUM(frequency_invoices) AS invoices,
 SUM(positive_sales_gbp) AS positive_sales_gbp,
 AVG(recency_days) AS mean_recency_days
FROM retail_rfm GROUP BY 1 ORDER BY MIN(frequency_invoices)
""").toPandas()
frequency_summary['positive_sales_gbp']=frequency_summary.positive_sales_gbp.map(float)
frequency_summary['customer_share']=frequency_summary.customers/frequency_summary.customers.sum()
frequency_summary['positive_sales_share']=frequency_summary.positive_sales_gbp/frequency_summary.positive_sales_gbp.sum()
assert int(frequency_summary.customers.sum()) == int(cohort_sizes.cohort_customers.sum())
assert abs(frequency_summary.positive_sales_gbp.sum()-monthly.identified_sales_gbp.sum()) < .0001
repeat_summary=spark.sql("""
SELECT COUNT(*) AS identified_customers,
 SUM(CASE WHEN frequency_invoices>=2 THEN 1 ELSE 0 END) AS repeat_customers,
 SUM(CASE WHEN frequency_invoices>=2 THEN positive_sales_gbp ELSE 0 END) AS repeat_customer_sales_gbp,
 SUM(positive_sales_gbp) AS identified_sales_gbp
FROM retail_rfm
""").toPandas()
repeat_customer_share=float(repeat_summary.repeat_customers.iloc[0]/repeat_summary.identified_customers.iloc[0])
repeat_sales_share=float(repeat_summary.repeat_customer_sales_gbp.iloc[0]/repeat_summary.identified_sales_gbp.iloc[0])
display(frequency_summary.round(4))
print(f'Repeat purchasers: {repeat_customer_share:.2%} of identified customers; {repeat_sales_share:.2%} of identified positive sales.')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Test sensitivity to ambiguous exact duplicates
# MAGIC 
# MAGIC A row is an exact duplicate when all eight source columns match. We compare keeping all source rows with keeping one copy. Customer activity uses distinct customer-month pairs, so identical-row removal should not change retention; monetary totals can change. This is a sensitivity analysis, not proof that either duplicate policy is the business truth.

# COMMAND ----------

dedup=raw.drop_duplicates()
def positive_sale_mask(frame):
    return (~frame.InvoiceNo.str.upper().str.startswith('C')) & frame.Quantity.astype(int).gt(0) & frame.UnitPrice.astype(float).gt(0)
complete_mask=raw.InvoiceDate.lt(COMPLETE_END)
dedup_complete=dedup.InvoiceDate.lt(COMPLETE_END)
def decimal_total(frame):
    return sum(Decimal(p)*int(q) for p,q in zip(frame.UnitPrice,frame.Quantity))
original_sales=decimal_total(raw[positive_sale_mask(raw)&complete_mask])
dedup_sales=decimal_total(dedup[positive_sale_mask(dedup)&dedup_complete])
sensitivity=pd.DataFrame([
 {'duplicate_policy':'retain all source rows','source_rows':len(raw),'complete_month_positive_sales_gbp':float(original_sales)},
 {'duplicate_policy':'one copy of exact eight-column rows','source_rows':len(dedup),'complete_month_positive_sales_gbp':float(dedup_sales)}
])
assert abs(float(original_sales)-monthly.positive_sales_gbp.sum())<.0001
orig_pairs=set(zip(raw.loc[positive_sale_mask(raw)&complete_mask&raw.CustomerID.ne(''),'CustomerID'],
                   raw.loc[positive_sale_mask(raw)&complete_mask&raw.CustomerID.ne(''),'InvoiceDate'].str[:7]))
dedup_pairs=set(zip(dedup.loc[positive_sale_mask(dedup)&dedup_complete&dedup.CustomerID.ne(''),'CustomerID'],
                    dedup.loc[positive_sale_mask(dedup)&dedup_complete&dedup.CustomerID.ne(''),'InvoiceDate'].str[:7]))
assert orig_pairs==dedup_pairs
sensitivity_delta_pct=float((original_sales-dedup_sales)/original_sales*100)
display(sensitivity)
print(f'Exact-row deduplication lowers complete-month positive sales by {sensitivity_delta_pct:.3f}%; customer-month activity is unchanged.')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Save a reconciled run record
# MAGIC 
# MAGIC All outputs are aggregates. Results include exclusion counts, fixed cohort denominators, explicitly missing future periods, monthly amounts and a duplicate-policy comparison. The raw compressed public dataset remains separate from result tables. Checks fail rather than silently continue when source bytes, row counts, money reconciliation, cohort bounds or duplicate invariance change.

# COMMAND ----------

summary = {
 'source_rows':len(raw), 'missing_customer_rows':int(raw.CustomerID.eq('').sum()),
 'missing_description_rows':int(raw.Description.eq('').sum()), 'exact_duplicate_rows':raw_duplicates,
 'complete_months':len(monthly), 'complete_month_positive_sales_gbp':float(original_sales),
 'complete_month_cancellation_credit_gbp':float(monthly.cancellation_credit_gbp.sum()),
 'identified_positive_sales_coverage':float(monthly.identified_sales_gbp.sum()/monthly.positive_sales_gbp.sum()),
 'identified_customers_complete_months':int(frequency_summary.customers.sum()),
 'month1_jan_to_oct_cohort_customers':int(m1.cohort_customers.sum()),
 'month1_jan_to_oct_active_customers':int(m1.active_customers.sum()),
 'month1_jan_to_oct_weighted_retention':month1_weighted,
 'repeat_customer_share':repeat_customer_share, 'repeat_customer_positive_sales_share':repeat_sales_share,
 'duplicate_sensitivity_sales_delta_pct':sensitivity_delta_pct,
}
outputs={'quality_audit.csv':quality,'monthly_invoice_values.csv':monthly,'cohort_retention.csv':cohorts,
         'cohort_sizes.csv':cohort_sizes,'frequency_summary.csv':frequency_summary,'duplicate_sensitivity.csv':sensitivity}
for name,frame in outputs.items(): frame.to_csv(output_dir/name,index=False)
(output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(output_dir/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
configuration={'complete_period_end_exclusive':COMPLETE_END,'cohort_definition':'first observed positive purchase month',
 'cohort_denominator':'fixed original identified cohort size','unobserved_cells':'missing, not zero',
 'duplicate_policy':'retain all source rows; exact-row-deduplication sensitivity provided',
 'monetary_precision':'DECIMAL(18,4) prices and DECIMAL(24,4) line values',
 'csv_sha256':CSV_SHA256,'zip_sha256':ZIP_SHA256,'original_workbook_sha256':XLSX_SHA256,
 'sql_engine':'Apache Spark','data_route':data_route,'databricks_workspace_execution':False}
(output_dir/'configuration.json').write_text(json.dumps(configuration,indent=2)+'\n')
checks=['source archive/workbook or bundled CSV SHA256','full row/column count','source price precision',
 'Spark raw count parity','exact duplicate count parity','exclusive class row reconciliation',
 'Decimal signed-value reconciliation','12 complete observed months','cohort month 0 equals one',
 'observed retention within 0–1','future cells missing','cohort/RFM customer parity',
 'identified monetary reconciliation','Spark/pandas positive sales parity','duplicate customer-month invariance']
print(json.dumps(summary,indent=2))
print('Passed',len(checks),'checks. Results saved to:',output_dir)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Explain the business decisions and limits
# MAGIC 
# MAGIC - **Retention:** use equal-age cohort comparisons to decide which onboarding experiences deserve a controlled test. A low observed return rate alone does not reveal why customers did not return.
# MAGIC - **Revenue quality:** inspect unidentified purchases, credit conventions and duplicate ingestion with the data owner before tying the dashboard to financial reporting.
# MAGIC - **Customer concentration:** repeat customers may contribute a large share of observed positive sales. This does not prove a retention campaign pays for itself, and wholesale behavior may differ from consumer behavior.
# MAGIC - **Operational next step:** obtain an invoice-line key, payment and refund links, margins, acquisition dates, consent and campaign exposure. Define incremental contribution margin and a holdout group before spending.
# MAGIC 
# MAGIC **Trade-offs to explain:** retaining ambiguous duplicate rows; separating unidentified transactions from cohort denominators; first-observed versus true acquisition; zero activity versus incomplete observation; fixed versus changing cohort denominators; Decimal arithmetic; driver-side workbook parsing followed by Spark SQL. This 541k-row teaching snapshot fits local memory. For larger production sources, land validated files in governed storage and read them directly with Spark instead of creating a driver-side DataFrame.
# MAGIC 
# MAGIC The extract is historical and from one retailer. It ends partway through December, contains anonymous IDs, and has no costs, campaign assignments or observation of shopping elsewhere. This is a descriptive measurement project, not a forecast or a causal marketing evaluation.
# MAGIC 
# MAGIC ## Sources and attribution
# MAGIC 
# MAGIC Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. [DOI:10.24432/C5BW33](https://doi.org/10.24432/C5BW33). [Dataset page](https://archive.ics.uci.edu/dataset/352/online+retail). Data licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Format conversion and analysis are additions; all original rows are retained.
# MAGIC 
# MAGIC [Databricks notebook import/export](https://docs.databricks.com/aws/en/notebooks/notebook-export-import) · [Serverless dependencies](https://docs.databricks.com/aws/en/compute/serverless/dependencies) · [Serverless limitations](https://docs.databricks.com/aws/en/compute/serverless/limitations)
