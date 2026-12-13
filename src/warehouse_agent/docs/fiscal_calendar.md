# Fiscal calendar

Owner: Corporate Finance.

## Fiscal year

The fiscal year runs from 1 October to 30 September. A fiscal year is named after the calendar year in which it ends: fiscal year 2026 (FY2026) runs from 1 October 2025 to 30 September 2026, and FY2025 ran from 1 October 2024 to 30 September 2025.

## Fiscal quarters

- Q1: October, November, December (the holiday quarter)
- Q2: January, February, March
- Q3: April, May, June
- Q4: July, August, September

The warehouse table dim_date already carries `fiscal_year`, `fiscal_quarter` and a `fiscal_period` label such as FY2026-Q1, so reports should join on dim_date rather than compute fiscal periods by hand.

## Holiday season

The holiday season is fiscal Q1. Product launches happen in September, at the end of fiscal Q4, so launch-week sales fall into Q4 and the following holiday demand falls into Q1 of the next fiscal year.

## Reporting dates

Quarterly results are closed on the tenth business day after quarter end. Year-over-year comparisons always compare the same fiscal quarter.
