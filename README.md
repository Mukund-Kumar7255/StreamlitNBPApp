# Customer Product Recommendation Pipeline

This project builds product recommendations from customer product ownership, scores the candidates, applies customer and vertical-specific business rules, and can store the results in SQL Server.

## Pipeline From Start To Finish

1. **Prepare customer product data.** The customer-level input is stored in `FullCustomerDataWithUcp`. Product ownership and vertical ownership are represented as arrays such as `ProductsOwned` and `VerticalsOwned`.
2. **Build ALS interactions.** `3.build_als_training_data.py` converts customer/product ownership into customer-product interactions for Spark ALS.
3. **Split and train.** The training scripts split the interactions, train ALS models, and save recommendation candidates. `train_all_chunks.py` and `train_missing_als_chunks.py` support chunked runs.
4. **Merge customer data and recommendations.** `8.merge_customer_data_with_recommendations.py` attaches customer attributes to recommendation rows and retains up to four recommendations per customer.
5. **Calculate association metrics.** `9.calculate_support_confidence_lift.py` calculates support, confidence, and lift for recommended products.
6. **Calculate weighted final scores.** `12.calculate_weighted_final_score.py` normalizes ALS score and association metrics, calculates `FinalScore`, and ranks recommendations.
7. **Apply business rules.** `13.apply_final_score_business_rules.py` applies the customer eligibility rules, vertical 3/4/5 percentile candidates, and balance-tier fallback described below.
8. **Inspect results.** `eda.py` reads the business-rule Parquet output and prints its schema, count, columns, and sample rows.
9. **Optionally store results in SQL Server.** `14.store_business_rules_to_sql.py` writes business-rule results to its configured SQL Server table.

The main business-rule input is `CustomerDataWithFinalScore`; script 13 writes to `CustomerDataWithBusinessRules` by default. Script 13 overwrites its output Parquet folder each run.

## Business Rules In Script 13

Script 13 first limits the input to customers whose `VerticalsOwned` array contains vertical ID 3, 4, or 5. By default it selects up to 100,000 distinct eligible customers and keeps all recommendation rows for each selected customer. Use `--limit 0` to process all customers with one of those verticals.

For each customer, existing recommendation rows are ordered by `FinalRank` ascending and then `RecommendedProductId` ascending. Product-replacement rules assign products to the first four existing rows and set both `Rank` and `FinalRank` to 1 through 4. They do not add recommendation rows. If a product ID changes, product-specific score and association metric columns are set to null because those metrics describe the original candidate.

Rules run in this priority order:

1. **Young daughter nominee:** applies when `Nominee1_Age < 10` and `Nominee1_Relation` is `daughter` (case-insensitive). The first four rows receive:

   | Rank | Product ID |
   | ---: | ---: |
   | 1 | 59 |
   | 2 | 39 |
   | 3 | 41 |
   | 4 | 18 |

2. **Minor customer or minor nominee:** applies when `Age < 18`, or when `Nominee1_Age < 18` and the nominee is a son, or is a daughter with `Nominee1_Age > 9`. The customer-age condition is an independent OR branch, so a customer under 18 qualifies regardless of nominee data. The first four rows receive:

   | Rank | Product ID |
   | ---: | ---: |
   | 1 | 66 |
   | 2 | 39 |
   | 3 | 41 |
   | 4 | 60 |

   The young-daughter rule takes priority if both child and minor conditions match.

3. **Senior customer or senior nominee:** applies when `Age >= 55`, or when `Nominee1_Age >= 55` and the nominee relation is `mother` or `father`. This senior mapping is used only when the customer did not match the child or minor rules. The first four rows receive:

   | Rank | Product ID |
   | ---: | ---: |
   | 1 | 53 |
   | 2 | 16 |
   | 3 | 60 |
   | 4 | 18 |

4. **Vertical 3/4/5 percentile candidates:** applies to customers with no match in the three rules above and a usable positive `MailParcel_TotalAmount`. Script 13 aggregates the maximum `MailParcel_TotalAmount` and `MailParcel_BaseAmount` per customer over the vertical 3/4/5 population. It calculates approximate P25, P50, and P75 thresholds. The recommendation segment uses the total amount; the base amount segment is calculated for reference but does not choose products.

   | Total amount segment | Product IDs, in rank order |
   | --- | --- |
   | P0–P25 | 41, 60, 68, 69 |
   | P25–P50 | 41, 39, 68, 65 |
   | P50–P75 | 60, 18, 68, 69 |
   | P75–P100 | 39, 60, 65, 67 |

   A null total amount is labeled `UNKNOWN`; a total amount at or below zero is labeled `NO_AMOUNT`. Neither receives a percentile candidate list. Equal amounts can fall into the same segment, so percentile segment sizes are not guaranteed to be exactly 25% each.

5. **Balance-tier fallback:** applies only when none of the child, minor, senior, or vertical percentile rules applies and `SumAssuredAmount` is non-null and nonnegative. It changes ranks only for recommendation rows whose product IDs are in the mapping below; for an eligible balance customer, rows without a matching mapped product are filtered out.

   | `SumAssuredAmount` | Product ID to rank mapping |
   | --- | --- |
   | Below 50,000 | 46:1, 41:2 |
   | 50,000 to below 200,000 | 41:1, 60:2, 39:3 |
   | 200,000 to 500,000 inclusive | 60:1, 18:2, 39:3, 16:4 |
   | Above 500,000 to 1,000,000 inclusive | 60:1, 18:2, 16:3 |
   | Above 1,000,000 | 60:1, 18:2, 16:3 |

The original input columns are preserved in the script 13 output; temporary eligibility, segment, and ranking columns are removed.

## Run Script 13

From PowerShell in the project directory:

```powershell
python .\13.apply_final_score_business_rules.py --limit 100000
```

This processes up to 100,000 distinct customers with vertical 3/4/5. To process all matching customers:

```powershell
python .\13.apply_final_score_business_rules.py --limit 0
```

The input and output can be overridden with `--input` and `--output`. Verify the printed input/output counts and sample rows, then inspect `CustomerDataWithBusinessRules` with `eda.py`.

## Current Limitations

- Product replacement changes the product ID on an existing recommendation row; it does not create additional rows. Customers with fewer than four source recommendation rows receive fewer than four forced products.
- Product-specific metrics are cleared on rows whose product IDs change; the script does not recalculate ALS or support/confidence/lift metrics for the replacement products.
- The percentile candidate IDs and balance-tier IDs are hard-coded in script 13. Update them there when product master mappings or business policy change.
- Spark can sometimes log a Windows temporary shuffle-file deletion warning during shutdown. Check the process exit code and preceding logs; a cleanup warning alone does not prove the job failed.