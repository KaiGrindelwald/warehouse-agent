"""Semantic layer over the warehouse: what each table and column means.

The agent never sees raw DDL alone. Schema retrieval searches these
descriptions to pick the tables a question needs, and the SQL prompt shows
only those tables with their descriptions and a few sample values.
Columns flagged ``pii`` are blocked by the SQL guard (data_governance.md).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    description: str
    pii: bool = False


@dataclass(frozen=True)
class Table:
    name: str
    description: str
    columns: tuple[Column, ...]
    joins: tuple[str, ...] = field(default_factory=tuple)   # human-readable join paths

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


C = Column
CATALOG: tuple[Table, ...] = (
    Table("dim_date", "Calendar and fiscal calendar, one row per day. Fiscal year starts 1 October and is named by the year it ends (FY2026 = Oct 2025 to Sep 2026).", (
        C("date", "DATE", "Calendar date; join to order_date, return_date, opened_date, delivered_date"),
        C("calendar_year", "INTEGER", "Calendar year"),
        C("calendar_quarter", "INTEGER", "Calendar quarter 1-4"),
        C("calendar_month", "INTEGER", "Calendar month 1-12"),
        C("month_name", "VARCHAR", "Month name, e.g. 'December'"),
        C("day_of_week", "VARCHAR", "Day name, e.g. 'Saturday'"),
        C("is_weekend", "BOOLEAN", "True on Saturday and Sunday"),
        C("fiscal_year", "INTEGER", "Fiscal year number, e.g. 2026 for Oct 2025 - Sep 2026"),
        C("fiscal_quarter", "INTEGER", "Fiscal quarter 1-4; Q1 = Oct-Dec (holiday quarter)"),
        C("fiscal_month", "INTEGER", "Fiscal month 1-12; 1 = October"),
        C("fiscal_period", "VARCHAR", "Label such as 'FY2026-Q1'"),
    ), ("dim_date.date = fact_sales.order_date",)),
    Table("dim_region", "Sales regions and their regional heads.", (
        C("region", "VARCHAR", "Region name: 'Americas', 'EMEA' or 'APAC'"),
        C("region_head", "VARCHAR", "Name of the regional head"),
    ), ("dim_region.region = dim_store.region",)),
    Table("dim_store", "Stores: physical stores (flagship or mall) and one online store per region.", (
        C("store_id", "INTEGER", "Store key"),
        C("store_name", "VARCHAR", "Store name, e.g. 'Lumen Hyderabad Flagship' or 'Lumen Online APAC'"),
        C("store_type", "VARCHAR", "'flagship', 'mall' or 'online'"),
        C("city", "VARCHAR", "City; NULL for online stores"),
        C("country", "VARCHAR", "Country; NULL for online stores"),
        C("region", "VARCHAR", "Region of the store: 'Americas', 'EMEA', 'APAC'"),
        C("opened_date", "DATE", "Date the store opened"),
        C("square_feet", "INTEGER", "Floor area; NULL for online stores"),
    ), ("dim_store.store_id = fact_sales.store_id",)),
    Table("dim_product", "Product catalog: devices, accessories and CarePlus service plans, with list price and unit cost.", (
        C("product_id", "INTEGER", "Product key"),
        C("sku", "VARCHAR", "Stock keeping unit code"),
        C("product_name", "VARCHAR", "Product name, e.g. 'Lumen Phone 17 Pro'"),
        C("category", "VARCHAR", "'Phone', 'Laptop', 'Tablet', 'Wearable', 'Audio', 'Accessory' or 'Service' (CarePlus plans)"),
        C("product_family", "VARCHAR", "Family, e.g. 'Phone Pro', 'Book Air', 'Pulse Watch', 'CarePlus'"),
        C("launch_date", "DATE", "Launch date"),
        C("discontinued_date", "DATE", "Date sales stopped; NULL if still sold"),
        C("list_price_usd", "DOUBLE", "List price in USD"),
        C("unit_cost_usd", "DOUBLE", "Cost per unit in USD"),
    ), ("dim_product.product_id = fact_sales.product_id",)),
    Table("dim_customer", "Customers with segment, location and loyalty tier.", (
        C("customer_id", "INTEGER", "Customer key"),
        C("segment", "VARCHAR", "'Consumer', 'Education' or 'Business'"),
        C("country", "VARCHAR", "Customer country"),
        C("region", "VARCHAR", "Customer region"),
        C("signup_date", "DATE", "Date the customer account was created"),
        C("loyalty_tier", "VARCHAR", "'None', 'Silver', 'Gold' or 'Platinum'"),
        C("email", "VARCHAR", "Email address (restricted PII)", pii=True),
        C("phone", "VARCHAR", "Phone number (restricted PII)", pii=True),
    ), ("dim_customer.customer_id = fact_sales.customer_id",)),
    Table("fact_sales", "Sales order lines: one row per product line in an order, with quantity, discount, revenue and cost.", (
        C("order_id", "INTEGER", "Order number; one order can have several lines"),
        C("line_number", "INTEGER", "Line within the order"),
        C("order_date", "DATE", "Date of the order"),
        C("store_id", "INTEGER", "Store that made the sale (online orders use the region's online store)"),
        C("customer_id", "INTEGER", "Customer who placed the order"),
        C("product_id", "INTEGER", "Product sold"),
        C("channel", "VARCHAR", "'store' or 'online'"),
        C("quantity", "INTEGER", "Units sold on the line"),
        C("unit_price_usd", "DOUBLE", "List price per unit at the time of sale"),
        C("discount_pct", "DOUBLE", "Discount applied to the whole order as a fraction, e.g. 0.10 = 10%"),
        C("discount_approval_id", "VARCHAR", "Approval reference for discounts above 15%; NULL if none"),
        C("net_amount_usd", "DOUBLE", "Line revenue after discount, before returns"),
        C("cost_amount_usd", "DOUBLE", "Line cost of goods"),
    ), ("fact_sales.(order_id, line_number) = fact_returns.(order_id, line_number)",
        "fact_sales.order_id = fact_shipments.order_id")),
    Table("fact_returns", "Returned order lines with reason, refund and restocking fee.", (
        C("return_id", "INTEGER", "Return key"),
        C("order_id", "INTEGER", "Order of the returned line"),
        C("line_number", "INTEGER", "Line of the returned product"),
        C("return_date", "DATE", "Date the return was processed"),
        C("reason", "VARCHAR", "'Defective', 'Changed mind', 'Wrong item' or 'Damaged in transit'"),
        C("quantity_returned", "INTEGER", "Units returned"),
        C("refund_amount_usd", "DOUBLE", "Amount refunded to the customer, after any restocking fee"),
        C("restocking_fee_usd", "DOUBLE", "Restocking fee kept"),
    ), ("fact_returns.(order_id, line_number) = fact_sales.(order_id, line_number)",)),
    Table("fact_shipments", "Deliveries of online orders: carrier, ship date and delivery date.", (
        C("shipment_id", "INTEGER", "Shipment key"),
        C("order_id", "INTEGER", "Online order shipped"),
        C("carrier", "VARCHAR", "'SwiftShip', 'GlobalPost' or 'AeroCargo'"),
        C("ship_date", "DATE", "Date the order left the warehouse"),
        C("delivered_date", "DATE", "Date the customer received it"),
    ), ("fact_shipments.order_id = fact_sales.order_id",)),
    Table("fact_support_tickets", "Customer support tickets about purchased products, with priority, resolution date and CSAT rating.", (
        C("ticket_id", "INTEGER", "Ticket key"),
        C("customer_id", "INTEGER", "Customer who opened the ticket"),
        C("product_id", "INTEGER", "Product the ticket is about"),
        C("order_id", "INTEGER", "Order in which the product was bought"),
        C("opened_date", "DATE", "Date the ticket was opened"),
        C("resolved_date", "DATE", "Date resolved; NULL while still open"),
        C("channel", "VARCHAR", "'chat', 'phone' or 'store'"),
        C("issue_category", "VARCHAR", "'Battery', 'Display', 'Software', 'Connectivity', 'Keyboard' or 'Billing'"),
        C("priority", "VARCHAR", "'P1' (highest), 'P2' or 'P3'"),
        C("csat_score", "INTEGER", "Customer rating 1-5 after resolution; NULL if not rated"),
        C("covered_by_careplus", "BOOLEAN", "True if the order included a CarePlus plan"),
    ), ("fact_support_tickets.product_id = dim_product.product_id",
        "fact_support_tickets.customer_id = dim_customer.customer_id")),
)

TABLES: dict[str, Table] = {t.name: t for t in CATALOG}
PII_COLUMNS: set[str] = {c.name for t in CATALOG for c in t.columns if c.pii}

# Foreign-key graph used to pull in the tables needed to join retrieved ones.
FK_EDGES: dict[str, set[str]] = {
    "fact_sales": {"dim_date", "dim_store", "dim_product", "dim_customer"},
    "fact_returns": {"fact_sales"},
    "fact_shipments": {"fact_sales"},
    "fact_support_tickets": {"dim_product", "dim_customer", "fact_sales"},
    "dim_store": {"dim_region"},
}


def table_text(t: Table) -> str:
    """Text indexed for schema retrieval."""
    cols = "; ".join(f"{c.name}: {c.description}" for c in t.columns)
    return f"{t.name}. {t.description} Columns: {cols}"
