# Metric definitions

Owner: Finance Analytics. These definitions are the source of truth for every dashboard and report. When a metric is reported for a period, sales are assigned to the period of their order date unless a definition says otherwise.

## Gross sales and net revenue

Gross sales is the sum of `net_amount_usd` in fact_sales, that is, line revenue after discounts and before returns.

Net revenue is gross sales minus refunds. Refunds (`refund_amount_usd` in fact_returns) are attributed to the period of the original order, not the return date, so a December order returned in January reduces December's net revenue.

## Gross margin

Gross margin is gross sales minus cost of goods (`cost_amount_usd`). Gross margin percentage is gross margin divided by gross sales, expressed as a percentage. Returns are excluded from margin calculations.

## Average order value (AOV)

AOV is gross sales divided by the number of distinct orders in the period.

## Return rate

Return rate is units returned divided by units sold, for orders placed in the period. Units sold is the sum of `quantity` in fact_sales; units returned is the sum of `quantity_returned` in fact_returns for those orders.

## CarePlus attach rate

CarePlus attach rate is the number of CarePlus units sold divided by the number of eligible device units sold in the same period. Eligible devices are the Phone, Laptop, Tablet and Wearable categories. Audio products and accessories are not eligible.

## Active customer

A customer is active if they placed at least one order in the 365 days up to and including the reporting date. A repeat customer is one with two or more distinct orders in the period.
