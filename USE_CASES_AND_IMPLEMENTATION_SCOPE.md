# Customer Product Recommendation System - Use Cases

## 1. Project Goal

Build a customer product recommendation system that combines:

- Customer product ownership history
- Spark ALS personalized recommendations
- Association metrics
- Customer and product business rules
- SQL Server storage
- An interactive Streamlit dashboard

The objective is to identify the most suitable product recommendations for each customer and make them available to relationship officers and business teams.

## 2. End-to-End Implemented Use Cases

### UC-01: Prepare Customer Product Data

**Actor:** Data engineer or data analyst

**Goal:** Convert raw customer, product, vertical and nominee data into a customer-level analytics dataset.

**Main inputs:**

- Customer master data
- Owned products
- Vertical ownership
- Customer and nominee age
- Balance and mail/parcel amount fields

**Main process:**

1. Read the source customer dataset.
2. Clean and normalize customer fields.
3. Convert product ownership and vertical ownership into arrays.
4. Remove or handle invalid values where required.
5. Create a customer-level summary dataset.

**Expected output:**

- `FullCustomerDataWithUcp`
- One deduplicated row per customer
- Arrays for owned products and owned verticals

**Business value:** Establishes the common customer dataset used by the remaining pipeline.

---

### UC-02: Create ALS Training Interactions

**Actor:** Data scientist or ML engineer

**Goal:** Convert customer ownership into implicit-feedback training interactions.

**Main process:**

1. Read customer product ownership data.
2. Explode `ProductsOwned` or `ProductPurchaseCounts`.
3. Remove duplicate customer-product interactions.
4. Assign a rating of `1.0` to observed ownership interactions.

**Expected output:**

- `ALS_TrainingData`
- Columns: `CustomerId`, `ProductId`, `Rating`

**Business value:** Creates the input required to train a collaborative-filtering model.

---

### UC-03: Split and Train ALS Models

**Actor:** ML engineer

**Goal:** Train Spark ALS models for personalized product recommendations.

**Main process:**

1. Split training data into chunks or use the complete dataset.
2. Convert identifiers to Spark ALS user and item columns.
3. Train the ALS model using customer-product interactions.
4. Generate top candidate products for each customer.
5. Keep ALS score and rank in the output.

**Key ALS concepts:**

- Matrix factorization learns latent user and item patterns.
- High ALS score indicates stronger estimated customer preference.
- Cold-start records are excluded according to the configured strategy.

**Expected output:**

- `ALS_Recommendations*`
- Columns: `CustomerId`, `RecommendedProductId`, `Score`, `Rank`

**Business value:** Generates customer-specific unseen product candidates.

---

### UC-04: Filter Owned Products and Limit Candidates

**Actor:** ML engineer or recommendation analyst

**Goal:** Ensure recommendations contain relevant unseen products.

**Main process:**

1. Identify products already owned by the customer.
2. Remove those products from ALS candidates.
3. Rank remaining candidates by score.
4. Keep the top four recommendations per customer.

**Expected output:**

- A maximum of four unique new products per customer
- Ordered recommendation ranks

**Business value:** Prevents recommending products a customer already owns.

---

### UC-05: Merge Recommendations with Customer Details

**Actor:** Data engineer

**Goal:** Attach customer attributes to recommendation records.

**Main process:**

1. Deduplicate customer master data by `CustomerId`.
2. Deduplicate ALS recommendations by customer and product.
3. Join recommendations to customer attributes.
4. Retain recommendation ranks and ALS scores.

**Expected output:**

- `CustomerDataWithALSRecommendations`
- Customer attributes plus recommendation candidates

**Business value:** Provides the combined customer-and-recommendation dataset needed for metric and policy processing.

---

### UC-06: Calculate Support, Confidence and Lift

**Actor:** Data scientist

**Goal:** Measure the strength of relationships between owned and recommended products.

**Main process:**

1. Identify existing products owned by each customer.
2. Identify recommended products for the same customer.
3. Calculate:

**Support:**

`support = customers_with_both / total_customers`

**Confidence:**

`confidence = customers_with_both / customers_with_existing_product`

**Lift:**

`lift = confidence / recommended_product_support`

**How this project calculates them:** Script 9 uses distinct customers in the merged recommendation dataset as `total_customers`. For each existing product A and recommended product B, it counts customers who own A (`customers_with_existing_product`), customers who receive recommendation B (`customers_with_recommended_product`), and customers who both own A and receive B (`customers_with_both`). It calculates pair metrics, then averages support, confidence and lift across existing products A for each recommended product B. The resulting product-level averages are joined back to recommendation rows by B.

**Interpretation caution:** In the current implementation, `customers_with_recommended_product` means customers who were recommended B in this dataset; it is not a count of customers who actually own or later purchased B. Therefore, present these as recommendation-pair association indicators, not as purchase-validated association-rule metrics or proof of customer demand. A purchase-based lift analysis needs observed ownership/purchase counts for both A and B over a clearly defined population. Script 9 also does not use a time-based holdout for these measures.

**Expected output:**

- `support`
- `confidence`
- `lift`

**Business value:** Identifies product associations that occur more strongly than random expectation.

---

### UC-07: Apply NBP and Demographic Business Rules

**Actor:** Product policy owner or operations team

**Goal:** Modify or enforce recommendations according to NBP eligibility rules.

**Main process:**

1. Evaluate customer age and nominee age.
2. Evaluate nominee relationship.
3. Identify customers eligible for young-daughter, minor or senior mappings.
4. Replace or adjust recommendation products when an applicable rule is matched.
5. Apply the highest-priority rule only where both general and specific conditions are matched.

**Examples:**

- Young-daughter nominee rules take priority over general minor rules.
- Senior rules apply only where higher-priority rules do not match.
- Product IDs and rank mappings follow approved business policy.

**Expected output:**

- Adjusted recommendation products and ranks
- Preserved customer master attributes

**Business value:** Ensures recommendation output follows approved demographic and policy requirements.

---

### UC-08: Build Vertical 3/4/5 Candidate Products

**Actor:** Product strategy team

**Goal:** Generate segment-specific product candidates for vertical 3, 4 and 5 customers.

**Main process:**

1. Identify customers owning target vertical 3, 4 or 5 products.
2. Aggregate positive mail/parcel total amounts.
3. Calculate P25, P50 and P75 thresholds.
4. Assign a customer to P0-P25, P25-P50, P50-P75 or P75-P100.
5. Map each segment to approved product candidates.

**Expected output:**

- `CustomerDataWithVertical345Candidates`
- Segment labels and ranked candidate products

**Business value:** Supports segment-based cross-selling rather than one universal recommendation order.

---

### UC-09: Calculate Weighted Final Score

**Actor:** Data scientist or recommendation owner

**Goal:** Combine ALS and association signals into one ranking score.

**Example weights implemented in the project:**

- ALS score: 45%
- Lift: 30%
- Support: 15%
- Confidence: 10%

**Main process:**

1. Normalize the four measures per customer where applicable.
2. Multiply each normalized value by its configured weight.
3. Sum the weighted values.
4. Rank products using `FinalScore`.

**Expected output:**

- `FinalScore`
- `FinalRank`

**Business value:** Creates a single explainable final ranking score.

---

### UC-10: Apply Final Balance-Tier and Percentile Rules

**Actor:** Operations or product policy team

**Goal:** Apply final fallback and balance-tier policy rules.

**Main process:**

1. Apply young-daughter, minor and senior rules in priority order.
2. Apply vertical 3/4/5 percentile candidates.
3. Apply balance-tier fallback rules when no earlier rule matches.
4. Remove only temporary internal columns.
5. Preserve original customer and recommendation fields.

**Expected output:**

- `CustomerDataWithBusinessRules`
- Final recommendation products
- Final recommendation ranks
- Final score and association metrics

**Business value:** Produces policy-compliant final recommendations.

---

### UC-11: Store Recommendations in SQL Server

**Actor:** Data engineer or operations team

**Goal:** Make final recommendations available to downstream systems.

**Main process:**

1. Read final business-rule output.
2. Validate customer and product identifiers.
3. Insert or update SQL Server records.
4. Track batch progress for resumable execution.

**Expected output:**

- Final recommendations available in a SQL table
- Batch and checkpoint records where resumable insertion is used

**Business value:** Supports reporting and integration with operational applications.

---

### UC-12: Search a Customer by Mobile Number

**Actor:** Relationship officer or branch employee

**Goal:** Quickly locate a customer's recommendation records.

**Main process:**

1. Enter a mobile number in the Streamlit dashboard.
2. Search `DimCustomer` in UCP SQL Server.
3. Obtain matching customer IDs.
4. Filter the Parquet recommendation dataset.
5. Display matching customer and recommendation records.

**Expected output:**

- Matching customer count
- Customer details
- Product recommendations
- Final score and rank information

**Business value:** Provides a fast path from mobile number to relevant recommendations.

**Deployment dependency:** Streamlit hosting must have a reachable SQL Server and valid database authentication.

---

### UC-13: Randomly Review Customers

**Actor:** Business analyst or demo user

**Goal:** Review an unbiased sample of customers instead of sequential records.

**Main process:**

1. Load the matching customer population.
2. Select random customer IDs.
3. Keep the selection stable during normal reruns.
4. Refresh the selection when the randomize action is used or filters change.

**Expected output:**

- Up to 100 customer records
- Randomized customer selection
- Updated recommendation and product details

**Business value:** Supports quality review, dashboard demonstrations and exploratory testing.

---

### UC-14: Export Displayed Recommendations

**Actor:** Relationship officer or campaign analyst

**Goal:** Download the currently displayed recommendation set.

**Main process:**

1. Prepare the visible customer/recommendation table.
2. Convert it to CSV.
3. Download through the Streamlit interface.

**Expected output:**

- CSV file containing displayed customer recommendation records

**Business value:** Enables offline review and downstream campaign preparation.

---

## 3. Proposed Future Use Cases

These items are not currently confirmed as implemented:

- Customer ID search
- Product-category filters
- FinalScore range filters
- Rank filters
- Vertical filters
- Sortable table columns
- Customer row selection and detail panel
- Authentication and role-based access
- Audit history of viewed recommendations
- Excel export
- Charts for score distribution and product popularity
- Model monitoring and recommendation drift alerts
- A/B testing between ALS and business-rule recommendations
- Recalculation explanations for why a product was recommended
- Secure cloud storage for Parquet data

## 4. Verification Checklist

Before implementation is considered complete, verify:

- Raw source data contains required customer fields.
- ALS training produces unique customer-product interactions.
- Already-owned products are removed from recommendations.
- Top recommendations are retained consistently.
- Support, confidence and lift formulas are validated by an analyst.
- Final-score weights are approved.
- Young-daughter, minor, senior and balance mappings match policy approval.
- Percentile thresholds produce expected customer segments.
- Mobile-number SQL search returns expected customer IDs.
- Streamlit handles missing data and SQL connection failures gracefully.
- Downloaded CSV content matches the visible dashboard table.
- Sensitive customer data is excluded from public repositories.
- Streamlit deployment can access required data and SQL resources.

## 5. Slide-by-Slide Presentation Content

Use this as a 10-15 minute presentation outline. Keep the main slides focused on the story; move detailed rule tables and implementation parameters to an appendix.

### Slide 1: Title

**Title:** Personalized Customer Product Recommendation Pipeline

**Subtitle:** From customer ownership data to ranked recommendations and business-rule delivery

**Say:** "This project combines customer product history, machine-learning recommendations, association metrics, business rules and a dashboard to help identify relevant products for each customer."

**Visual:** A simple left-to-right flow: Customer Data -> ALS -> Scoring and Rules -> SQL and Dashboard.

### Slide 2: Business Problem

**Cover:**

- Customers have different product ownership and needs.
- A common product list cannot reflect each customer's ownership history.
- Recommendation candidates need ranking and policy checks before business use.
- Analysts and officers need a way to inspect customer-level recommendations.

**Say:** "The challenge is not only to predict a product, but also to remove products already owned, apply business policy, and make the result easy to review."

**Visual:** Show the contrast between one generic product list and a customer-specific ranked list.

### Slide 3: Project Objectives and Scope

**Objectives:**

1. Prepare customer-product interactions for model training.
2. Generate personalized unseen-product candidates using Spark ALS.
3. Enrich and rank candidates using association measures and a weighted score.
4. Apply customer, nominee, vertical and balance-based business rules.
5. Store final results and provide a Streamlit review workflow.

**Scope note:** This is a recommendation pipeline and review dashboard. Do not describe it as an automated sales, eligibility approval or policy decision system unless those capabilities are separately implemented and approved.

### Slide 4: Data Inputs and Preparation

**Show:**

- Customer identifier and customer attributes
- Products already owned
- Owned verticals
- Customer/nominee age and relationship fields
- Balance and mail/parcel amount fields used by business rules

**Explain:** Customer-level data is cleaned and summarized. Product ownership is converted into customer-product interactions. The pipeline uses Parquet datasets between Spark stages.

**Visual:** Raw source -> cleaned customer-level dataset -> ALS interaction table.

**Presenter check:** Confirm the actual source names, row counts, date range and data permissions before adding them to slides. Never show real mobile numbers or identifiable customer records.

### Slide 5: ALS Model Training

**Explain:**

- Each observed customer-product ownership is represented as an interaction with rating `1.0`.
- Spark ALS learns latent customer and product factors from these interactions.
- The model generates candidate products with a predicted ALS score.
- Chunked scripts support processing large training datasets.

**Visual:** Customer-product interaction matrix -> ALS factorization -> candidate products and scores.

**Say:** "ALS uses patterns across customers and products to estimate which unseen products may be relevant to each customer."

**Important:** Report the exact model configuration used for the run being presented; this repository contains scripts with different ALS configurations.

**Model variants present in the repository:**

- Script 5 uses a random 80/20 interaction split, `rank=10`, `maxIter=5`, `regParam=0.1`, `alpha=20`, `implicitPrefs=True`, and `seed=42`. It computes Precision@K, Recall@K, Hit Rate@K and DCG@K on the held-out interactions. Its saved recommendation columns are `ProductId` and `PredictedRating`; check/transform the schema before passing them to downstream scripts that expect `RecommendedProductId` and `Score`.
- Script 6 trains on the full input with `rank=3`, `maxIter=4`, `regParam=0.0001`, `alpha=1.0`, and `implicitPrefs=False`. It does not create a train/test evaluation split.
- Script 7 trains models per chunk with `rank=20`, `maxIter=15`, `regParam=0.05`, `alpha=40`, and `implicitPrefs=False`; it generates extra candidates, removes known products, then keeps up to four. `train_all_chunks.py` is another per-chunk implementation with different parameters.

These are alternative experiments/workflows, not steps to run one after another as if they were a single model. Choose the exact model path, verify its input/output paths and schema, and report only the configuration and evaluation results from the run you actually used. The training interactions are all assigned `Rating=1.0`, so `implicitPrefs` must be checked carefully: some scripts treat this as implicit feedback, while others configure explicit-feedback ALS.

### Slide 6: Candidate Generation and Enrichment

**Explain:**

1. Generate top candidate products for each customer.
2. Remove products already owned by that customer.
3. Keep the configured top recommendations per customer.
4. Join recommendations back to customer attributes.

**Visual:** ALS candidates -> remove owned products -> top-ranked candidates -> customer-enriched rows.

**Key fields:** `CustomerId`, `RecommendedProductId`, ALS `Score`, rank, owned products and customer attributes.

### Slide 7: Recommendation Association and Final Score

**Explain:** Support, confidence and lift add product association signals to the ALS score. The project normalizes these measures and computes a weighted score.

**Basis in script 9:** For each pair (existing product A, recommended product B), `support = customers who own A and are recommended B / all distinct customers`; `confidence = customers who own A and are recommended B / customers who own A`; `lift = confidence / (customers recommended B / all distinct customers)`. Script 9 averages each pair metric over A for each B. Here, recommendation frequency is used for B, not verified purchase/ownership frequency, so label these as recommendation-pair indicators unless the metric implementation is changed and validated against observed purchases.

**Weights currently configured in script 12:**

- Normalized ALS score: 45%
- Normalized lift: 30%
- Normalized support: 15%
- Normalized confidence: 10%

**Formula:**

`FinalScore = 0.45 x ALS_Score_Normalized + 0.30 x Lift_Normalized + 0.15 x Support_Normalized + 0.10 x Confidence_Normalized`

**Visual:** Four weighted inputs -> `FinalScore` -> final rank.

**Presenter check:** State that these are configured weights, not proof that this score is calibrated or improves sales. Include validation results only if measured.

### Slide 8: Business Rules and Segmentation

**Explain the priority flow:**

1. Young-daughter nominee rule
2. Minor customer/nominee rule
3. Senior customer/nominee rule
4. Vertical 3/4/5 percentile candidates
5. Balance-tier fallback when earlier rules do not apply

**Visual:** A decision tree showing each rule and its fallback path.

**Say:** "The model proposes candidates; business rules adjust or prioritize them for specified customer groups."

**Presenter check:** Confirm product mappings and policy thresholds with the business owner before presenting them as approved policy. Put detailed product IDs and thresholds in an appendix, not the main slide.

### Slide 9: End-to-End Architecture

**Show the implemented flow:**

`Customer data -> ALS interactions -> model training -> candidate recommendations -> customer enrichment -> association metrics -> weighted final score -> business rules -> Parquet output -> SQL Server / Streamlit`

**Relevant stages:** Scripts 1-9 prepare, train and enrich data; scripts 11-13 apply policy and score/rank; script 14 stores business-rule output in SQL. Chunk orchestration scripts support large ALS workloads.

**Visual:** A pipeline diagram. Label Parquet as the intermediate data format and mark optional SQL publication separately.

### Slide 10: SQL Storage and Dashboard

**Dashboard capabilities in the current app:**

- Search by mobile number through the configured UCP SQL Server connection.
- Review a random sample of customers.
- Inspect customer attributes and product recommendations.
- View recommendation scores and product summary chart.
- Download the displayed sample as CSV.

**SQL stage:** The pipeline writes final business-rule output to the configured SQL Server table using a merge/upsert keyed by customer and recommended product.

**Visual:** Screenshot of the dashboard using synthetic or masked data, plus a small SQL output arrow.

**Deployment note:** The dashboard requires its Parquet dataset and SQL Server connectivity/authentication. A hosted demo needs approved cloud data access and credentials; local Windows trusted authentication does not automatically transfer to Streamlit hosting.

### Slide 11: Demonstration Journey

**Demo steps:**

1. Open the dashboard.
2. Show the total matching customer count.
3. Randomize a sample or search using an approved test mobile number.
4. Point out owned products, recommended product, rank and score.
5. Show the recommended-product chart.
6. Download the displayed rows as CSV.

**Privacy:** Use synthetic or masked data. Do not display real customer details in a public presentation or recording.

### Slide 12: Results and Evaluation

Show measured facts from the actual run, such as:

- Number of source customers processed
- Number of unique customer-product interactions
- Number of customers receiving recommendations
- Number of recommendation rows written
- Runtime and processing environment
- Percentage of candidates removed because they were already owned
- Rule-match counts by rule category
- Offline recommendation metrics, if evaluated

**Do not invent results.** The repository describes pipeline logic but does not, by itself, establish model accuracy, sales uplift, customer conversion or business impact. If no offline evaluation or controlled experiment has been run, say that evaluation is future work.

### Slide 13: Limitations and Next Steps

**Current limitations to discuss:**

- ALS recommendations depend on available customer-product history.
- Cold-start strategy can exclude customers/products without sufficient interactions.
- Some product mappings and score weights are configured in code and require business approval.
- Product replacement by a business rule may not recalculate product-specific ALS or association metrics.
- Dashboard hosting requires secure access to data and SQL resources.
- Recommendations need offline validation and business monitoring before operational reliance.

**Possible next steps:**

- Validate mappings, score weights and thresholds with business owners.
- Measure ranking quality using a time-based holdout and agreed offline metrics.
- Run a controlled pilot or A/B test before claiming business uplift.
- Add authentication, auditability and role-based access if required.
- Add model monitoring and a secure cloud data strategy.

### Slide 14: Closing

**Recap:**

1. Customer history becomes ALS recommendation candidates.
2. Association metrics and weighted scoring rank candidates.
3. Business rules apply segment-specific adjustments.
4. SQL and Streamlit make the resulting data available for review.

**Closing statement:** "The project establishes an end-to-end foundation for customer-specific product recommendations. The next step is to validate recommendation quality and business rules with approved data and a measured pilot."

## 6. Suggested Appendix

- Detailed ALS parameters for the exact run presented
- Support, confidence and lift definitions
- Weighted score formula and configured weights
- Business-rule product mappings and thresholds
- Dataset schemas and example rows with synthetic identifiers
- SQL table structure and merge key
- Runtime, row counts and evaluation results
- Known limitations and deployment requirements

## 7. Detailed Model-Building and Project Run Order

This repository contains multiple experiments and alternative scripts. Use the sequence below to explain the end-to-end design, but do not assume every numbered script is a directly compatible command in one fixed run. Confirm each script's input path, output path and column names before running it.

### Phase A: Source and Customer-Level Data

1. **Check source volume:** `1.allcustomerdatatonewucp.py` runs a `COUNT_BIG(*)` query against `UCP.dbo.AllCustomerData`. It is a source-row count check; it does not build the customer Parquet dataset.
2. **Build one row per customer:** `2.customer_product_summary.py` reads `UCP.dbo.AllCustomerData`, groups by `CustomerId`, collects product IDs into `ProductsOwned`, vertical IDs into `VerticalsOwned`, keeps a non-null representative value for other fields, adds product/vertical counts, and writes `FullCustomerDataWithUcp`.
3. **Verify:** Inspect schema, customer count, nulls and sample rows. Confirm product IDs and customer IDs have expected types and that sensitive values are not exposed in presentation material.

### Phase B: ALS Training Data

4. **Create interactions:** `3.build_als_training_data.py` reads `FullCustomerDataWithUcp`. It prefers `ProductPurchaseCounts` when available; otherwise it explodes `ProductsOwned`. It casts IDs to numeric values, removes nulls and duplicate customer-product pairs, assigns `Rating=1.0`, and writes `ALS_TrainingData`.
5. **Verify interaction data:** Check required columns (`CustomerId`, `ProductId`, `Rating`), distinct pair counts, nulls, and whether every rating is 1.0.
6. **Optional chunking:** `4.split_als_training_data.py` partitions interactions by `CustomerId` into `ALS_Training_Chunks`, keeping one customer's interactions together. Other scripts refer to `ALS_TrainingData_10Chunks`; these paths are not identical, so verify or configure the paths before running a trainer.

### Phase C: Choose and Evaluate an ALS Training Path

Choose a training path based on the experiment/run you intend to present. Do not combine model outputs from different variants without recording their configuration and reconciling schemas.

| Path | Configuration and behavior | Main caution |
| --- | --- | --- |
| `5.train_als_and_save_recommendations.py` | Random 80/20 split; rank 10, 5 iterations, regularization 0.1, alpha 20, `implicitPrefs=True`, seed 42. Calculates Precision@K, Recall@K, Hit Rate@K and DCG@K. | Saves `ProductId`/`PredictedRating`; downstream scripts may require `RecommendedProductId`/`Score`. This script does not remove known products before saving. |
| `6.train_als_full_dataset.py` | Fits the full input; rank 3, 4 iterations, regularization 0.0001, alpha 1.0, `implicitPrefs=False`, seed 42; generates up to four recommendations. | No held-out evaluation in this script; does not itself filter already-owned products. |
| `7.train_als_first_chunk_with_timing.py` | Processes chunk inputs; rank 20, 15 iterations, regularization 0.05, alpha 40, `implicitPrefs=False`, seed 42. Requests extra candidates, removes known products, retains up to four, and normalizes scores. | Verify the actual loop/path and ensure the saved recommendation schema matches the next stage. |
| `train_all_chunks.py` | Runs separate per-chunk models in subprocesses; its model settings differ from script 7. | Each chunk learns from its own partition, not one shared global model; compare/evaluate before treating outputs as equivalent to a global model. |

**Model evaluation:** For the script 5 path, keep the generated metrics output and record the K value, train/test counts, and actual metric values. The code uses a random interaction split, not a time-based split. For other paths, do not claim these evaluation results unless they were separately calculated. Define the evaluation protocol before comparing models.

### Phase D: Normalize Recommendation Rows and Enrich

7. **Standardize the output contract:** Before downstream processing, ensure the recommendation dataset contains `CustomerId`, `RecommendedProductId`, `Score`, and `Rank`. Map source-specific names only after checking they have the same meaning.
8. **Remove owned products and keep top candidates:** Apply this where the chosen model path has not already done it. The chunked path includes a known-item filter; the full-data script does not. Keep the final candidate count consistent (the project commonly targets up to four per customer).
9. **Merge customer attributes:** `8.merge_customer_data_with_recommendations.py` deduplicates customer master rows, deduplicates customer-product recommendations, ranks by score, keeps up to four recommendation rows, joins customer fields, and writes `CustomerDataWithALSRecommendations`.

### Phase E: Association Indicators, Scores and Business Rules

10. **Calculate association indicators:** `9.calculate_support_confidence_lift.py` reads merged data and uses `ProductsOwned` plus `RecommendedProductId`. See Section 8 for its exact denominators and aggregation. It writes `ALS_Recommendation_Metrics`.
11. **Apply NBP rank-one rules:** `11.apply_nbp_business_rules.py` applies configured SSA/SCSS/BJB eligibility and replaces the rank-one recommendation product where a rule matches. It writes `CustomerDataWithNBPRecommendations`.
12. **Calculate weighted score:** `12.calculate_weighted_final_score.py` min-max normalizes ALS score, lift, support and confidence per customer; combines them with configured weights 45%, 30%, 15% and 10%; then assigns `FinalRank`. Constant per-customer ranges are set to zero by the current implementation. It writes `CustomerDataWithFinalScore`.
13. **Apply final customer/vertical/balance rules:** `13.apply_final_score_business_rules.py` applies child/nominee, minor, senior, vertical percentile and balance-tier logic, then writes `CustomerDataWithBusinessRules`. When a rule replaces a product ID, product-specific score/association metrics may no longer describe the replacement product; check the rule output and documented limitations.
14. **Optional vertical analysis:** `15.build_vertical_345_candidates.py` builds a separate vertical 3/4/5 candidate output. Script 13 also contains vertical candidate logic, so determine whether script 15 is needed for the run rather than assuming both outputs are consumed automatically.

### Phase F: Publish and Review

15. **Store final output:** `14.store_business_rules_to_sql.py` reads `CustomerDataWithBusinessRules` and upserts to its configured SQL Server table using `(CustomerId, RecommendedProductId)` as the merge key. Its current default limit is 100,000 unique key rows; `--limit 0` processes all rows. Verify destination database/table, row counts and duplicate-key expectations before execution. `10.insert_500_scl_rows_to_sql.py` is a separate SQL-loading path with different inputs/table settings; do not treat it as the same destination as script 14.
16. **Review in Streamlit:** `streamlit_app.py` reads the `CustomerDataWithBusinessRules` Parquet folder, indexes customer IDs, supports mobile search through its configured UCP SQL connection, random customer sampling, recommendation review and CSV download.
17. **Close the loop:** Record job logs, input/output counts, runtime, rule-match counts and evaluation metrics. Have business owners validate product mappings, scoring weights and policy logic before operational use.

## 8. Exact Basis of Support, Confidence and Lift

Script 9 creates indicators for each pair `(A, B)`, where A is an existing owned product and B is a product recommended to a customer:

- `N` = number of distinct customers in the merged dataset.
- `n(A)` = distinct customers whose `ProductsOwned` contains A.
- `n(B)` = distinct customers who have B in `RecommendedProductId` in the recommendation dataset.
- `n(A,B)` = distinct customers who own A and are recommended B.

The implemented pair calculations are:

`support(A,B) = n(A,B) / N`

`confidence(A -> B) = n(A,B) / n(A)`

`recommendation_frequency(B) = n(B) / N`

`lift(A -> B) = confidence(A -> B) / recommendation_frequency(B)`

**Small presentation example:** Suppose the merged dataset has 10 distinct customers, 4 own product A, 5 are recommended product B, and 3 both own A and are recommended B. Then support is `3/10 = 0.30`, confidence is `3/4 = 0.75`, recommendation frequency for B is `5/10 = 0.50`, and the implemented lift is `0.75/0.50 = 1.50`. These example counts are illustrative only; replace them with actual run values if presenting project results.

Script 9 then takes the average of each pair metric across existing products A for each recommended product B, and joins those product-level averages back to recommendation rows. The final score script uses these averaged values alongside normalized ALS score.

**Important methodological distinction:** In this code, `n(B)` is recommendation frequency, not observed ownership or a later purchase of B. Therefore, the current lift is not purchase-validated product-association lift. Do not present it as proof that recommending B causes a purchase or that customers actually bought B. To report conventional purchase-association lift, calculate `n(B)` and `n(A,B)` from observed product ownership/purchases over a defined population/time window, and validate recommendations on held-out future purchases. Keep this distinction explicit in the presentation.

## 9. What to Report for This Project

Separate **implemented processing** from **measured outcomes**:

- **Implemented:** Spark customer aggregation; binary customer-product interactions; ALS training variants; candidate generation; optional seen-item filtering; customer enrichment; support/confidence/lift indicators; weighted score and ranking; business-rule processing; SQL upsert; Streamlit review and CSV export.
- **Measure from actual runs:** input customers, unique interactions, recommendations generated, candidates removed as already owned, final rows, SQL rows inserted/updated, elapsed time, memory/compute configuration and rule-match counts.
- **Measure before claiming model quality:** Precision@K, Recall@K, Hit Rate@K, NDCG/DCG or other agreed offline metrics on a suitable holdout. Only script 5 currently computes a random interaction-split metric set; record its actual output and explain the split limitations.
- **Measure before claiming business impact:** controlled pilot or A/B test with approved outcome definitions. The pipeline code alone does not demonstrate sales uplift or conversion improvement.

For reproducibility, include the exact script/model variant, parameters, dataset version/date range, random seed, output paths and evaluation results used for the presentation.
