# End-to-End Recommendation Pipeline

This document describes the project flow implemented in the scripts in this workspace and explains how the recommendation model is trained, how association metrics are calculated, how business rules are applied, and how final product rankings are generated.

## 1. Project flow overview

The pipeline works in stages:

1. Build the ALS training dataset from customer ownership data.
2. Split and train ALS on training chunks.
3. Generate candidate recommendations for each customer.
4. Remove products already owned and keep the top recommendations per customer.
5. Merge recommendation output back to customer master data.
6. Calculate support, confidence, and lift for each recommended product.
7. Apply NBP business rules to replace or adjust rank-1 recommendations.
8. Calculate a weighted final recommendation score.
9. Re-rank recommendations by final score.
10. Insert the final results into SQL Server.

Relevant scripts:

- [3.build_als_training_data.py](3.build_als_training_data.py)
- [4.split_als_training_data.py](4.split_als_training_data.py)
- [7.train_als_first_chunk_with_timing.py](7.train_als_first_chunk_with_timing.py)
- [8.merge_customer_data_with_recommendations.py](8.merge_customer_data_with_recommendations.py)
- [9.calculate_support_confidence_lift.py](9.calculate_support_confidence_lift.py)
- [11.apply_nbp_business_rules.py](11.apply_nbp_business_rules.py)
- [12.calculate_weighted_final_score.py](12.calculate_weighted_final_score.py)
- [10.insert_500_scl_rows_to_sql.py](10.insert_500_scl_rows_to_sql.py)

---

## 2. Data preparation for ALS

The training data is built from customer product ownership using [3.build_als_training_data.py](3.build_als_training_data.py).

### 2.1 Inputs

The source comes from the parquet folder: `FullCustomerDataWithUcp`.

The script expects a customer record file containing at least:

- `CustomerId`
- either `ProductsOwned` or `ProductPurchaseCounts`

### 2.2 Binary implicit feedback conversion

The script converts customer-product ownership into a binary interaction dataset.

If `ProductsOwned` exists, it does:

- explode `ProductsOwned`
- cast the product id to long
- keep one row per customer-product pair

If `ProductPurchaseCounts` exists, it does:

- explode the product purchase list
- use the item id as the product identifier

Then it removes duplicates using:

- `CustomerId`
- `ProductId`

and assigns a rating of `1.0` for every observed interaction.

This is a classic binary implicit-feedback setup: a customer either owns or does not own the product, and the model learns from positive-only interactions.

### 2.3 ALS training data schema

The final ALS training data is shaped as:

- `CustomerId`
- `ProductId`
- `Rating`

where `Rating` is set to `1.0` for all observed interactions.

---

## 3. ALS model learning

The ALS model is trained in [7.train_als_first_chunk_with_timing.py](7.train_als_first_chunk_with_timing.py) and also in the global training script [5.train_als_and_save_recommendations.py](5.train_als_and_save_recommendations.py).

### 3.1 ALS parameters used

The project uses a matrix-factorization recommendation model from Spark MLlib:

- `userCol = "userId"`
- `itemCol = "itemId"`
- `ratingCol = "rating"`

The current chunked training configuration in [7.train_als_first_chunk_with_timing.py](7.train_als_first_chunk_with_timing.py) is:

- `rank = 20`
- `maxIter = 15`
- `regParam = 0.05`
- `alpha = 40.0`
- `implicitPrefs = False` in the chunked script
- `coldStartStrategy = "drop"`
- `nonnegative = True`
- `seed = 42`

The global script [5.train_als_and_save_recommendations.py](5.train_als_and_save_recommendations.py) uses:

- `rank = 10`
- `maxIter = 5`
- `regParam = 0.1`
- `alpha = 20.0`
- `implicitPrefs = True`
- `numUserBlocks = 4000`
- `numItemBlocks = 4000`
- `blockSize = 128`
- `coldStartStrategy = "drop"`
- `nonnegative = True`
- `seed = 42`

### 3.2 Why ALS is used here

The file uses customer-product interaction data. This is a recommendation problem where each customer has multiple owned products and the model estimates missing preference values for unseen products.

ALS learns latent factors for users and items so that the predicted preference between a user and an unseen product is high when they share similar patterns.

### 3.3 What the model outputs

ALS generates candidate products for each customer using:

- `model.recommendForAllUsers(top_k)`

The script keeps:

- `CustomerId`
- `RecommendedProductId`
- `Score`
- `RawRank`

The `Score` is the ALS predicted preference score.

---

## 4. Candidate generation and filtering

The chapter in [7.train_als_first_chunk_with_timing.py](7.train_als_first_chunk_with_timing.py) performs filtering before saving final recommendations.

### 4.1 Remove already-owned products

For each customer, the script builds a set of owned items and removes any recommendation where the recommended product is already in the customer’s owned list:

- `filter(~array_contains(owned_items, RecommendedProductId))`

This prevents duplicate recommendations for products a customer already has.

### 4.2 Keep top recommendations per customer

The script re-ranks the remaining candidates by:

- descending `Score`
- ascending `RecommendedProductId` as a tie-breaker

Then it keeps only the top 4 products per customer using:

- `row_number() over (partition by CustomerId order by Score desc, RecommendedProductId asc)`
- `Rank <= 4`

This ensures each customer gets at most 4 recommendation rows.

---

## 5. Merge recommendations with customer data

After ALS generates recommendations, [8.merge_customer_data_with_recommendations.py](8.merge_customer_data_with_recommendations.py) merges the recommendation rows back to the customer master dataset.

### 5.1 Important logic

- Customer data is deduplicated by `CustomerId` to avoid one-to-many explosion.
- Recommendations are deduplicated by `CustomerId` and `RecommendedProductId`.
- A per-customer rank is created using:
  - `Score` descending
  - `RecommendedProductId` ascending
- Only the top 4 recommendations are retained per customer.

The final merged output is saved to the folder `CustomerDataWithALSRecommendations` and contains customer attributes plus recommendation columns.

---

## 6. Support, confidence, and lift calculation

This is implemented in [9.calculate_support_confidence_lift.py](9.calculate_support_confidence_lift.py).

### 6.1 Input data

The script reads the merged data and expects:

- `CustomerId`
- `ProductsOwned`
- `RecommendedProductId`

### 6.2 Definitions

For each product pair:

- `ExistingProductId`: product already owned by the customer
- `RecommendedProductId`: product recommended to the customer

The script calculates:

- `customers_with_existing_product`
- `customers_with_recommended_product`
- `customers_with_both`
- total customer count

### 6.3 Formulas

Support:

- `support = customers_with_both / total_customers`

Confidence:

- `confidence = customers_with_both / customers_with_existing_product`

Recommended product support:

- `recommended_product_support = customers_with_recommended_product / total_customers`

Lift:

- `lift = confidence / recommended_product_support`

The script aggregates these metrics at the `RecommendedProductId` level by averaging across related product pairs and then joins them back to the merged recommendation rows.

The result is a dataset that contains:

- `CustomerId`
- `RecommendedProductId`
- `support`
- `confidence`
- `lift`

---

## 7. Apply business rules

The business-rule logic is implemented in [11.apply_nbp_business_rules.py](11.apply_nbp_business_rules.py).

### 7.1 Goal

Some recommendation slots are adjusted to enforce a business rule, especially when a customer is eligible for a high-priority product category.

### 7.2 Rule products

The script is parameterized with default business product IDs:

- `SSA_PRODUCT_ID = 59`
- `SCSS_PRODUCT_ID = 53`
- `BJB_PRODUCT_ID = 66`

These are used when the customer meets a condition based on relationship and age logic.

### 7.3 Rule conditions

The script creates one business-rule record per customer using columns such as:

- `Nominee1_Relation`
- `Nominee1_Age`
- `Age`
- `ProductsOwned`

It derives eligibility flags such as:

- `SSAEligible`
- `SCSSEligible`
- `BJBEligible`

and then picks the highest-priority business product if eligible.

### 7.4 How it affects ranking

When the first-ranked recommendation is eligible for a business rule, the script replaces the rank-1 recommended product with the business-rule product.

This is implemented with logic such as:

- if `Rank == 1` and `BusinessRuleProductId` is not null, replace `RecommendedProductId`
- otherwise keep the original product

The output is saved to `CustomerDataWithNBPRecommendations`.

---

## 8. Final weighted score and reranking

This is implemented in [12.calculate_weighted_final_score.py](12.calculate_weighted_final_score.py).

### 8.1 Score normalization

For each customer, the script applies min-max normalization across every recommendation row:

- `Score`
- `lift`
- `support`
- `confidence`

This makes all metrics comparable on the same 0-1 scale.

### 8.2 Weight formula

The weighted final score combines normalized components using fixed weights:

- `ALS_WEIGHT = 0.45`
- `LIFT_WEIGHT = 0.30`
- `SUPPORT_WEIGHT = 0.15`
- `CONFIDENCE_WEIGHT = 0.10`

The final score formula is:

- `FinalScore = ALS_Score_Normalized * 0.45 + Lift_Normalized * 0.30 + Support_Normalized * 0.15 + Confidence_Normalized * 0.10`

### 8.3 Final reranking

After the weighted score is computed, the script reranks recommendations for each customer by:

1. `FinalScore` descending
2. `Score` descending
3. `RecommendedProductId` ascending

This ensures the best products are placed at the top after adjusting for business rules and metric quality.

The reranking is implemented with:

- `Window.partitionBy("CustomerId")`
- `orderBy(F.col("FinalScore").desc(), F.col("Score").desc(), F.col("RecommendedProductId").asc())`

The final output is written to `CustomerDataWithFinalScore`.

---

## 9. Final SQL insertion

The insertion step is handled by [10.insert_500_scl_rows_to_sql.py](10.insert_500_scl_rows_to_sql.py).

### 9.1 Batch processing

The script uses customer-id-based batching rather than a pure row-count batch definition. It processes ranges of `CustomerId` values and writes them in batches to SQL Server.

It loads the tracker from:

- `tmp/batch_insert_tracker.json`

The tracker stores:

- `last_customer_id`
- `batch_id`
- `status`
- `rows_inserted`

### 9.2 Merge logic

For each batch, the script writes a SQL staging table and then runs a `MERGE` statement against the target table:

- `MERGE target USING staging ...`
- match on:
  - `CustomerId`
  - `RecommendedProductId`
  - `Rank`
- insert only if not matched

This makes repeated runs idempotent and prevents duplicates.

---

## 10. End-to-end summary

The pipeline is therefore:

1. Create binary implicit feedback data from customer ownership.
2. Train ALS to predict products a customer may like.
3. Generate candidate recommendations.
4. Filter out already-owned products and keep top 4 candidates per customer.
5. Merge customer and recommendation data.
6. Compute product association metrics: support, confidence, and lift.
7. Apply business rules to override some first-rank recommendations.
8. Normalize ALS score and metric values.
9. Compute final weighted score.
10. Re-rank recommendations by final score.
11. Persist results to SQL Server.

This creates a recommendation engine that blends collaborative filtering from ALS with business-driven constraints and ranking metrics.
