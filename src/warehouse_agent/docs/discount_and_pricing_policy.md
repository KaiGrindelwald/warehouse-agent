# Discount and pricing policy

Owner: Sales Finance. Discounts apply to a whole order and are recorded as a fraction in `discount_pct` (0.10 means 10%).

## Consumer customers

Consumer orders may receive promotional discounts of 5% or 10% during approved campaigns. The maximum consumer discount is 10%. Any consumer discount above 10% is a policy violation.

## Education customers

Verified students and educators receive the standard education discount of 10%. The education discount is capped at 10%; stacking it with promotions is not allowed, so any education order above 10% is a violation.

## Business customers

Account managers may give business customers discounts of up to 15% without approval. Discounts above 15% and up to 25% require written approval from the regional sales director; the approval reference is recorded in `discount_approval_id`. A business discount above 15% without an approval reference is a violation. Discounts above 25% are prohibited even with approval.

## Pricing

List prices are set globally in USD (`list_price_usd`) and change only at product launches. Stores cannot change list prices; all reductions must be recorded as discounts.

## Reporting

Sales Finance reviews discount violations monthly by segment and region.
