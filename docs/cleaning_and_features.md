# Cleaning and Feature Engineering

Produced by `python -m src.run_part_a`. Raw files in `data/raw/` are read only.

## Cleaning (`clean_orders`)

- Exact duplicate rows removed, first occurrence kept: 4080 to 4000 rows.
- `order_date` parsed with the DD-MM-YYYY format. The saved CSV stores it as ISO YYYY-MM-DD.
- `is_high_value_order` is True when `order_value_inr` > 705 (Q3 + 1.5 IQR). 410 orders are flagged. No outliers are deleted.
- The input DataFrame is copied and never modified in place.

## Imputation

| column | missing_filled | median_used | mean | skewness | min | max |
|---|---|---|---|---|---|---|
| restaurant_rating | 169 | 4.1 | 4.0841 | -0.1368 | 2.5 | 5 |
| customer_age | 195 | 41 | 40.867 | -0.0094 | 18 | 65 |

Both columns use the median, computed after de-duplication. The median is not pulled by extreme or clipped values, always lies inside the observed range, and keeps the column centre unchanged. Both columns are bounded (see min and max), so a central value is a safe fill. Filling with a constant slightly reduces the column variance, which is acceptable for the small share of rows affected.

## Feature engineering (`build_features`)

- `order_month`, `order_dayofweek` (Monday = 0) and `is_weekend` (Saturday and Sunday) come from `order_date`.
- `delay_min = actual_delivery_min - promised_eta_min`. Negative values mean early delivery and are kept.
- `delay_ratio = delay_min / promised_eta_min`, which is delay relative to the promised time.
- `value_per_item = order_value_inr / items_count`.
- `is_high_value_order` is stored as 0/1.
- `city_tier`, `cuisine_category`, `payment_mode` and `weather` are one-hot encoded with all levels kept (no dropped baseline), as 0/1 integers with spaces in names replaced by underscores.
- `customer_id`, `order_id` and `refund_requested` are retained. `order_date` (replaced by date features), `city` (the tier is used instead) and `membership_level` (replaced by its code) are dropped.
- No scaling is done in Part A. Scaling is fitted on training data only during modelling to avoid leakage.

## Distance bands

Edges are left-open and right-closed, except the first band which includes its lower edge. The last edge is infinity so every distance is covered.

| label | lower_edge | upper_edge | orders |
|---|---|---|---|
| 0-2km | 0 | 2 | 758 |
| 2-4km | 2 | 4 | 1471 |
| 4-6km | 4 | 6 | 1021 |
| 6-10km | 6 | 10 | 654 |
| 10km+ | 10 | inf | 96 |

## Membership encoding

| membership_level | code | orders |
|---|---|---|
| Basic | 0 | 677 |
| Silver | 1 | 1107 |
| Gold | 2 | 2216 |

Membership is an ordered tier, so it uses an explicit ordinal map: Basic = 0 < Silver = 1 < Gold = 2. Alphabetical (label-sorted) encoding would give Basic = 0, Gold = 1, Silver = 2, which makes Gold look lower than Silver. Distance-based and linear models would then learn a wrong ordering and the code would no longer reflect the increasing orders_last_90d thresholds that define the tiers.
