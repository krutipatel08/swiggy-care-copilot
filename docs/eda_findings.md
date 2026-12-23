# Exploratory Data Analysis

Basis: raw orders after removing exact duplicates (4000 rows). Missing values are excluded column by column. The raw file is not modified. Produced by `python -m src.run_part_a`.

## 1. Five-number summaries

| variable | min | Q1 | median | Q3 | max |
|---|---|---|---|---|---|
| order_value_inr | 95 | 245 | 311 | 429 | 8874 |
| delivery_distance_km | 0.4 | 2.4 | 3.7 | 5.4 | 14 |
| actual_delivery_min | 13 | 39 | 49 | 59 | 290 |
| restaurant_rating | 2.5 | 3.7 | 4.1 | 4.4 | 5 |

## 2. Skewness

| variable | skewness | mean | median |
|---|---|---|---|
| order_value_inr | 12.5939 | 396.1943 | 311 |
| delivery_distance_km | 1.0649 | 4.1334 | 3.7 |
| actual_delivery_min | 2.5992 | 50.93 | 49 |
| restaurant_rating | -0.1368 | 4.0841 | 4.1 |

`order_value_inr` is the most skewed variable (skewness 12.59). Its mean (396.2) is well above its median (311.0) and its maximum (8874) is far beyond Q3 (429). A small number of very large values form a long right tail and pull the mean up, so median-based statistics describe typical orders better than the mean.

## 3. Outliers by the 1.5 IQR rule

| variable | lower_fence | upper_fence | below | above | total | pct_of_non_missing |
|---|---|---|---|---|---|---|
| order_value_inr | -31 | 705 | 0 | 410 | 410 | 10.25 |
| delivery_distance_km | -2.1 | 9.9 | 0 | 105 | 105 | 2.62 |
| actual_delivery_min | 9 | 89 | 0 | 105 | 105 | 2.62 |
| restaurant_rating | 2.65 | 5.45 | 12 | 0 | 12 | 0.31 |

Outliers are flagged, not removed. Only `order_value_inr` is flagged downstream (`is_high_value_order`).

## 4. Correlation with refund_requested

Pearson correlation of each numerical column with the binary target, sorted by absolute value.

| variable | correlation | abs_correlation |
|---|---|---|
| actual_delivery_min | 0.3323 | 0.3323 |
| restaurant_rating | -0.1226 | 0.1226 |
| order_hour | 0.0784 | 0.0784 |
| items_count | 0.0503 | 0.0503 |
| avg_order_value_inr | 0.0366 | 0.0366 |
| orders_last_90d | -0.0364 | 0.0364 |
| customer_tenure_days | -0.0175 | 0.0175 |
| delivery_distance_km | 0.0161 | 0.0161 |
| promised_eta_min | 0.0143 | 0.0143 |
| customer_age | -0.0074 | 0.0074 |
| order_value_inr | 0.0032 | 0.0032 |

`actual_delivery_min` has the strongest linear association (0.332). Every other column is at or below 0.123 in absolute value, so no other single numerical column predicts refunds on its own.

## 5. Refund rate by group

### city_tier

| city_tier | orders | refunds | refund_rate_pct |
|---|---|---|---|
| Metro | 3183 | 320 | 10.05 |
| Tier-2 | 817 | 107 | 13.1 |

`Tier-2` has the highest refund rate (13.1%) and `Metro` the lowest (10.05%).

### payment_mode

| payment_mode | orders | refunds | refund_rate_pct |
|---|---|---|---|
| Card | 743 | 80 | 10.77 |
| Cash on Delivery | 694 | 84 | 12.1 |
| UPI | 2157 | 217 | 10.06 |
| Wallet | 406 | 46 | 11.33 |

`Cash on Delivery` has the highest refund rate (12.1%) and `UPI` the lowest (10.06%).

### weather

| weather | orders | refunds | refund_rate_pct |
|---|---|---|---|
| Clear | 3230 | 314 | 9.72 |
| Rain | 770 | 113 | 14.68 |

`Rain` has the highest refund rate (14.68%) and `Clear` the lowest (9.72%).
