# Dataset attribution

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33.

- Official dataset: https://archive.ics.uci.edu/dataset/352/online+retail
- Official archive: https://archive.ics.uci.edu/static/public/352/online+retail.zip
- License: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- The full 541,909-row dataset records a UK non-store retailer, December 1, 2010 through December 9, 2011. Many customers were wholesalers; unit prices are sterling.

`data/online_retail.csv.gz` converts the original workbook to compressed UTF-8 CSV. All eight columns, all rows, and source order are retained. Dates are formatted unambiguously; empty source fields remain empty. No rows are filtered or deduplicated in this file. Feature construction, monetary conventions, quality checks and analysis are additions by this project. `data/provenance.json` records hashes and the conversion. Original workbook source is downloadable from UCI; it is not duplicated in this repository.

The UCI metadata says no missing values, but the actual file contains missing customer IDs and descriptions. The notebook audits the file rather than assuming the metadata flag is correct.

Project code is MIT licensed. Dataset and derived data tables retain CC BY 4.0 attribution. No source endorsement is implied.
