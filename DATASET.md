# Dataset Specification

## Source

The manuscript evaluates the method using an Amazon product review dataset cited through an external Kaggle resource. The raw data are not redistributed by this repository.

The implementation accepts a local CSV file and maps common Amazon-review field names to a canonical schema.

## Required canonical fields

| Canonical field | Description |
|---|---|
| `user_id` | Customer/reviewer identifier |
| `item_id` | Product identifier |
| `rating` | Numeric user rating |
| `review_text` | Written review text |

## Recommended fields

| Canonical field | Description |
|---|---|
| `timestamp` | Review or interaction time |
| `category` | Product category |
| `price` | Product price |

## Accepted aliases

The preprocessing script recognizes common aliases such as:

- `CustomerID`, `reviewerID`, `user`, `userId` → `user_id`
- `ProductID`, `asin`, `product_id`, `item`, `itemId` → `item_id`
- `overall`, `stars`, `score` → `rating`
- `ReviewText`, `reviewText`, `text`, `review` → `review_text`
- `unixReviewTime`, `reviewTime`, `date` → `timestamp`
- `main_cat`, `product_category` → `category`
- `Price`, `product_price` → `price`

## Preprocessing

The pipeline performs:

1. schema mapping,
2. removal of records without user ID, item ID, rating, or review text,
3. rating coercion and validity checks,
4. currency-symbol removal and numeric price parsing,
5. timestamp parsing,
6. exact duplicate identification,
7. text normalization,
8. train-only vocabulary fitting,
9. category frequency handling,
10. deterministic split creation.

## Review reliability

The repository does not assume that every extreme rating is fake. Instead, suspicious signals reduce a review's reliability weight.

Signals include:

- short review length,
- exact duplicate review text,
- near-duplicate text,
- rating/polarity inconsistency,
- repeated user-item interaction,
- abnormal posting bursts,
- repeated review templates from one user.

The final reliability score is clipped to the configured minimum and 1.0.

## Split protocol

Default:

- train: 70%
- validation: 15%
- test: 15%

When valid timestamps are available and the user has enough interactions, interactions are sorted chronologically within user before assigning them to splits. This reduces leakage from future interactions into training.

Users with too few interactions for a stable per-user chronological split are assigned using the global seeded partition.

The split metadata file records:

- split ratios,
- seed,
- whether chronological splitting was used,
- row counts,
- unique users,
- unique items,
- timestamp coverage.

## Leakage controls

- Text vectorization is fit using training text only.
- Scaling parameters are estimated on training rows only.
- Stacking meta-features are out-of-fold.
- Validation/test labels are never used for model fitting.
- User-item overlap is allowed when evaluating repeated preference from known users/items, but exact interaction-row overlap is prohibited.
- A cold-start analysis can be added by filtering users/items absent from training.

## Expected limitations

The manuscript does not fully specify the exact Amazon snapshot, row count after filtering, dataset hash, or original train/validation/test ratio. Therefore, exact manuscript numbers cannot be guaranteed from an arbitrary Amazon review file.

For the final archival release, the authors should record:

- exact dataset URL,
- exact file name,
- retrieval date,
- SHA-256 checksum,
- row count before preprocessing,
- row count after preprocessing,
- final split sizes.

This information is necessary for exact numerical reproduction.
