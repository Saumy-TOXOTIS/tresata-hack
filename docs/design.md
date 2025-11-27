# Semantic Classification & Parsing Design

This document captures the approach for the IIT Madras hack problem: semantic column classification, phone/company parsing, and an MCP layer to expose the tools.

## Goals
- Classify columns into: `phone_number`, `company_name`, `country`, `date`, `other`, using **values only** (ignore headers).
- Parse:
  - Phone → `Country`, `Number`
  - Company → `Name`, `Legal`
- Provide CLI tools (`predict.py`, `parser.py`) and MCP connector.

## Data Insights (from training-data)
- `company.csv` (10k): ~84% contain a legal suffix from `legal.txt`; common endings: aps, s.r.o, as, ltd, gmbh, plc; len p50 ≈ 20 chars.
- `dates.csv` (15k): 62% contain letters, 79% digits; formats cover ISO, D/M/Y variants, textual months, timestamps; deliberate junk rows present.
- `phone.csv` (20k): noisy (40% letters, 14% start with `+`); `format_type` mixes phone tags and off-topic tags (`Company Name`, `Country Name`, date formats).
- `countries.txt` 206 entries; `legal.txt` 396 suffixes.

Implication: we need **robust heuristics** to tolerate contamination and **lightweight ML** to smooth edge cases.

## Feature & Heuristic Design
### Cell-level signals
- Character stats: length bins; digit/letter/space/punct ratios; entropy.
- Regex hits:
  - Phone: E.164 (`^\\+\\d{6,15}$`), NANP (`^\\(?\\d{3}\\)?[\\s.-]?\\d{3}[\\s.-]?\\d{4}$`), generic digit-with-punct, extension markers.
  - Date: ISO (`\\d{4}-\\d{2}-\\d{2}`), D/M/Y with `/` or `-`, dotted dates, textual months (`Jan|January`), ordinal day, timestamps with `T`/`Z`.
  - Country: exact match to `countries.txt` (case-insensitive, strip punctuation).
  - Company: presence of legal suffix from `legal.txt` (multi-word aware), commas/`&` frequency.
- n-grams: character 3–5-grams tf-idf sampled from cells for robustness to typos/junk.

### Column aggregation
- Proportion of cells matching each regex/category.
- Parse success rate with `phonenumbers` as a strong phone signal.
- Proportion of country-list matches.
- Legal-suffix density for company.
- Avg/median length; unique ratio; share empty/null.
- Punctuation patterns distribution (share of `+`, `-`, `/`, `.`, `,`, parentheses).
- Char-type dominance (digits-majority vs letters-majority).

### Classification strategy
1) **Heuristic priors** (deterministic wins):
   - If country-match share > τ_country → `country`.
   - If legal-suffix share > τ_company → `company_name`.
   - If date-regex density > τ_date → `date`.
   - If phone-parse success > τ_phone → `phone_number`.
2) **Model**: logistic regression or gradient boosting on aggregated stats + tf-idf char n-grams of sampled cells.
3) **Blend**: adjust model probabilities by heuristic priors (e.g., weight 0.7 model, 0.3 heuristics) and calibrate (Platt/temperature) to reduce ties. Return top-1 + full distribution.

### Thresholds (initial)
- τ_country: 0.5 of non-empty values in country list.
- τ_company: 0.35 legal-suffix density.
- τ_date: 0.5 date-regex hits.
- τ_phone: 0.4 phonenumbers parse success OR 0.6 generic phone regex hits.
These will be tuned on synthetic validation.

## Parsing Rules
### Phone
- Primary: `phonenumbers` parse; derive `Country` from region code; `Number` = national_number digits.
- Fallback: strip non-digits/`+`; infer country from prefix table; if unknown, country = `Unknown`, number = cleaned digits.
- Preserve original; optional `extension` field dropped unless needed.

### Company
- Normalize lowercase, collapse spaces, keep `&`/`-`/`.`.
- Find **longest** matching suffix from `legal.txt` in the tail (multi-word aware).
- Split: left → `Name` (trim/preserve case for display via title-case), right → `Legal` (as matched). If no suffix, `Legal` empty.
- Keep raw for audit.

## Training Approach
- Generate **synthetic columns**:
  - Sample rows from each class file.
  - Inject 5–15% noise by swapping cells from other classes to mimic contamination.
  - Vary column lengths (20–500 rows).
- Label by source class; keep noise indices for analysis.
- Train baseline model; evaluate with per-class F1 and on adversarial mixes (e.g., phone with country names).

### Current baseline implementation
- `train_model.py` builds a char 3–5-gram TF-IDF + Logistic Regression model on synthesized columns (defaults: 100 columns/class, ~80 rows/col, 10% noise).
- Outputs `model.joblib` storing `pipeline` and class order. Inference blends model probabilities (30% weight) with heuristics (70%) for stability.

## CLI Behaviors
- `predict.py --input PATH --column COL [--format json|table] [--sample N] [--threshold T]`
  - Load CSV; sample values; compute features; apply heuristics+model; print top class and probability table.
- `parser.py --input PATH [--all] [--threshold T]`
  - Classify all columns; pick highest-prob phone/company (or all above threshold if `--all`).
  - Append parsed fields (Phone → Country,Number; Company → Name,Legal) and write `output.csv`.
  - Log which column was parsed and why (probability + heuristic triggers).

## MCP Layer
- Expose tools: `list_files`, `predict_column(file, column)`, `parse_file(file)`.
- Flow: list available files (mounted), user picks → run predict → auto-parse phone/company → return `output.csv` path.

## Validation Plan
- Unit tests for regex/feature functions and parsing splits.
- Integration tests on small synthetic CSVs covering each class and mixed noise.
- Manual sanity on provided `training-data` treated as “unknown” CSVs.

## Deliverables Checklist
- `predict.py`, `parser.py` executables.
- MCP server file.
- `README.md` (setup, usage, design).
- 2-slide deck (architecture + model/heuristics/metrics).
- Demo video script/runbook.
