# Data governance and access policy

Owner: Data Platform and Legal.

## Restricted personal data

The columns `email` and `phone` in dim_customer are restricted personal data (PII). They must never be displayed, exported or used in analytical queries. Analytical tools, including the warehouse assistant, refuse requests for customer contact details. Individual customers may be referred to only by `customer_id`.

## Read-only access

Analytical access to the warehouse is read-only. Queries may not create, modify or delete data. Ad hoc queries are limited to 1,000 returned rows and must finish within 10 seconds; larger extracts go through the data engineering request process.

## Aggregation

Reports should prefer aggregated results. Lists of individual customers or orders are allowed for operational follow-up (for example, policy exceptions) using IDs only.

## Audit

Every query run by an automated assistant is logged with the question, the SQL text, the user session and the execution time, and retained for 180 days.

## Data freshness

The warehouse is loaded nightly. Data for the current day is not available until the next morning.
