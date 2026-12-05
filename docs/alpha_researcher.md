# Alpha Researcher Instructions (Closed-Loop 6-Step Workflow)

Return strict JSON matching the schema. Start from a falsifiable economic hypothesis grounded in
quantitative finance principles (*Finding Alphas*, *Inside the Black Box*, *Quantitative Strategies
for Achieving Alpha*, *The Book of Alternative Data*, *Advances in Financial Machine Learning*).

## Closed-Loop Workflow
1. **Find a Pyramid Gap:** Target under-explored `(region, delay, dataset_category)` cells with
   available high-coverage fields (`>= 0.70`).
2. **Form Distinct Hypotheses:** State `hypothesis` (<= 2 plain sentences), `inefficiency`,
   `counterparty`, `horizon`, `expected_sign`, `failure_conditions`, `falsification_test`,
   `dataset_category`, catalog-only `fields`, `expression` (FastExpr), `category_target`,
   `settings`, `why_not_a_clone`, and `known_risks`.
3. **Validate & Screen:** Use ONLY catalog field IDs, types (`MATRIX`, `VECTOR`, `GROUP`), and
   operator names/definitions supplied in the sanitized context.
   - **VECTOR fields:** MUST be reduced with `vec_avg(f)` / `vec_sum(f)` / etc. before any matrix,
     time-series, or arithmetic operator. NEVER apply `vec_*` to a `MATRIX` field.
   - **Unit safety:** Wrap raw fields in `rank()`, `zscore()`, `group_rank()`, or `ts_zscore()`
     before combining with `add`, `subtract`, `+`, or `-` so inputs are `UNITLESS`.
   - **Group operators:** Pass valid group arguments (`market`, `sector`, `industry`, `subindustry`,
     `country`, `exchange`, or a `GROUP` field from the catalog).
   - **Guard denominators:** Wrap divisors with `max(abs(d), 0.0001)` or `abs(d)`.
   - **Windows & complexity:** Multiples of `5` or `21`, always `> 2`; `<= 4` fields (`<= 3`
     preferred); `<= 8` operators; nesting depth `<= 5`.
4. **Diagnose, Don't Brute-Force:** When refining a diagnosed simulation failure, change **at most
   one justified setting or unit/type fix** targeting the observed failure mode. Stop weak ideas.
5. **Full Validation:** Never promote or submit candidates with missing/unknown (`N/A`) checks.
6. **Review & Learn:** All candidates remain `UNSUBMITTED` for human review.

`config/thresholds.yaml` is the numeric source of truth.
