"""Generate a deterministic retail data warehouse in DuckDB.

The company ("Lumen") sells phones, laptops, tablets, wearables, audio,
accessories and CarePlus service plans through physical stores and an online
store in three regions. Two fiscal years of activity: FY2025 and FY2026, where
a fiscal year starts on 1 October and is named by the calendar year it ends in.

Star schema:
    dim_date, dim_region, dim_store, dim_product, dim_customer
    fact_sales, fact_returns, fact_shipments, fact_support_tickets

The data deliberately contains the situations the policy documents talk
about (discounts above the caps, returns outside the window, late deliveries),
so that questions combining documents and data have non-trivial answers.

    python -m warehouse_agent.data.generate --out data/warehouse.duckdb
"""
from __future__ import annotations

import argparse
import hashlib
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

START = date(2024, 10, 1)   # first day of FY2025
END = date(2026, 9, 30)     # last day of FY2026

REGIONS = {
    "Americas": ["United States", "Canada", "Brazil", "Mexico"],
    "EMEA": ["United Kingdom", "Germany", "France", "United Arab Emirates"],
    "APAC": ["India", "Japan", "Australia", "Singapore"],
}
REGION_SHARE = {"Americas": 0.45, "EMEA": 0.30, "APAC": 0.25}
CITIES = {
    "United States": ["New York", "San Francisco", "Chicago", "Austin"],
    "Canada": ["Toronto", "Vancouver"],
    "Brazil": ["Sao Paulo"],
    "Mexico": ["Mexico City"],
    "United Kingdom": ["London", "Manchester"],
    "Germany": ["Berlin", "Munich"],
    "France": ["Paris", "Lyon"],
    "United Arab Emirates": ["Dubai"],
    "India": ["Hyderabad", "Mumbai", "Bengaluru", "Delhi"],
    "Japan": ["Tokyo", "Osaka"],
    "Australia": ["Sydney", "Melbourne"],
    "Singapore": ["Singapore"],
}

# (name, category, family, launch, discontinued, list_price, cost_ratio)
PRODUCTS = [
    ("Lumen Phone 15", "Phone", "Phone", "2023-09-22", "2025-09-19", 799, 0.58),
    ("Lumen Phone 15 Pro", "Phone", "Phone Pro", "2023-09-22", "2024-09-20", 999, 0.55),
    ("Lumen Phone 16", "Phone", "Phone", "2024-09-20", None, 799, 0.58),
    ("Lumen Phone 16 Pro", "Phone", "Phone Pro", "2024-09-20", "2025-09-19", 999, 0.55),
    ("Lumen Phone 16e", "Phone", "Phone", "2025-02-28", None, 599, 0.62),
    ("Lumen Phone 17", "Phone", "Phone", "2025-09-19", None, 829, 0.57),
    ("Lumen Phone 17 Pro", "Phone", "Phone Pro", "2025-09-19", None, 1099, 0.54),
    ("Lumen Phone 17 Pro Max", "Phone", "Phone Pro", "2025-09-19", None, 1199, 0.53),
    ("Lumen Book Air 13", "Laptop", "Book Air", "2024-03-08", None, 1099, 0.60),
    ("Lumen Book Air 15", "Laptop", "Book Air", "2024-03-08", None, 1299, 0.60),
    ("Lumen Book Pro 14", "Laptop", "Book Pro", "2024-11-08", None, 1599, 0.57),
    ("Lumen Book Pro 16", "Laptop", "Book Pro", "2024-11-08", None, 2499, 0.55),
    ("Lumen Slate", "Tablet", "Slate", "2025-03-12", None, 349, 0.62),
    ("Lumen Slate Air", "Tablet", "Slate", "2024-05-15", None, 599, 0.60),
    ("Lumen Slate Pro", "Tablet", "Slate Pro", "2024-05-15", None, 999, 0.56),
    ("Lumen Slate Mini", "Tablet", "Slate", "2024-10-23", None, 499, 0.61),
    ("Lumen Pulse Watch S10", "Wearable", "Pulse Watch", "2024-09-20", "2025-09-19", 399, 0.55),
    ("Lumen Pulse Watch S11", "Wearable", "Pulse Watch", "2025-09-19", None, 429, 0.55),
    ("Lumen Pulse Watch Ultra", "Wearable", "Pulse Watch Ultra", "2024-09-20", None, 799, 0.52),
    ("Lumen Pulse Watch SE", "Wearable", "Pulse Watch", "2023-09-22", None, 249, 0.60),
    ("Lumen Buds 4", "Audio", "Buds", "2024-09-20", None, 129, 0.45),
    ("Lumen Buds Pro 2", "Audio", "Buds Pro", "2022-09-23", "2025-09-19", 249, 0.42),
    ("Lumen Buds Pro 3", "Audio", "Buds Pro", "2025-09-19", None, 249, 0.42),
    ("Lumen Max Headphones", "Audio", "Max", "2024-09-20", None, 549, 0.48),
    ("MagCharge Cable", "Accessory", "Power", "2022-01-01", None, 19, 0.25),
    ("20W Power Adapter", "Accessory", "Power", "2022-01-01", None, 19, 0.30),
    ("Lumen Silicone Case", "Accessory", "Cases", "2022-01-01", None, 49, 0.20),
    ("Lumen Pencil Pro", "Accessory", "Input", "2024-05-15", None, 129, 0.35),
    ("Lumen Keyboard Folio", "Accessory", "Input", "2024-05-15", None, 299, 0.38),
    ("CarePlus for Phone", "Service", "CarePlus", "2022-01-01", None, 199, 0.15),
    ("CarePlus for Laptop", "Service", "CarePlus", "2022-01-01", None, 299, 0.15),
    ("CarePlus for Tablet", "Service", "CarePlus", "2022-01-01", None, 149, 0.15),
    ("CarePlus for Watch", "Service", "CarePlus", "2022-01-01", None, 99, 0.15),
]
CAREPLUS_FOR = {"Phone": "CarePlus for Phone", "Laptop": "CarePlus for Laptop",
                "Tablet": "CarePlus for Tablet", "Wearable": "CarePlus for Watch"}
MAIN_CATEGORY_WEIGHTS = {"Phone": 0.36, "Accessory": 0.17, "Audio": 0.13, "Wearable": 0.11,
                         "Laptop": 0.11, "Tablet": 0.09, "Service": 0.03}
ATTACH_RATE = {"Americas": 0.30, "EMEA": 0.22, "APAC": 0.18}
SLA_DAYS = {"Americas": 3, "EMEA": 4, "APAC": 5}   # documented in shipping_and_delivery_sla.md
RETURN_RATE = {"Phone": 0.045, "Laptop": 0.065, "Tablet": 0.05, "Wearable": 0.06,
               "Audio": 0.08, "Accessory": 0.035, "Service": 0.0}
N_CUSTOMERS = 20_000
TARGET_ORDERS = 100_000


def _fiscal(d: date) -> tuple[int, int, int]:
    """(fiscal_year, fiscal_quarter, fiscal_month) for a date; FY starts 1 Oct."""
    fy = d.year + 1 if d.month >= 10 else d.year
    fm = (d.month - 10) % 12 + 1
    return fy, (fm - 1) // 3 + 1, fm


def build_dim_date() -> pd.DataFrame:
    days = pd.date_range(date(2023, 10, 1), date(2027, 9, 30), freq="D")
    rows = []
    for ts in days:
        d = ts.date()
        fy, fq, fm = _fiscal(d)
        rows.append({
            "date": d, "calendar_year": d.year, "calendar_quarter": (d.month - 1) // 3 + 1,
            "calendar_month": d.month, "month_name": ts.strftime("%B"),
            "day_of_week": ts.strftime("%A"), "is_weekend": ts.day_of_week >= 5,
            "fiscal_year": fy, "fiscal_quarter": fq, "fiscal_month": fm,
            "fiscal_period": f"FY{fy}-Q{fq}",
        })
    return pd.DataFrame(rows)


def build_regions() -> pd.DataFrame:
    heads = {"Americas": "Maria Alvarez", "EMEA": "Lukas Becker", "APAC": "Ananya Rao"}
    return pd.DataFrame([{"region": r, "region_head": heads[r], "sla_days": SLA_DAYS[r]}
                         for r in REGIONS]).drop(columns=["sla_days"])


def build_stores(rng: np.random.Generator) -> pd.DataFrame:
    rows, sid = [], 1
    for region, countries in REGIONS.items():
        for country in countries:
            for i, city in enumerate(CITIES[country]):
                stype = "flagship" if i == 0 and country in (
                    "United States", "United Kingdom", "Japan", "India", "Germany") else "mall"
                opened = START - timedelta(days=int(rng.integers(200, 3000)))
                rows.append({"store_id": sid, "store_name": f"Lumen {city}" + (" Flagship" if stype == "flagship" else ""),
                             "store_type": stype, "city": city, "country": country, "region": region,
                             "opened_date": opened, "square_feet": int(rng.integers(6, 30)) * 1000})
                sid += 1
        rows.append({"store_id": sid, "store_name": f"Lumen Online {region}", "store_type": "online",
                     "city": None, "country": None, "region": region,
                     "opened_date": date(2015, 1, 1), "square_feet": None})
        sid += 1
    return pd.DataFrame(rows)


def build_products() -> pd.DataFrame:
    rows = []
    for i, (name, cat, fam, launch, disc, price, cr) in enumerate(PRODUCTS, start=1):
        rows.append({"product_id": i, "sku": f"LMN-{cat[:3].upper()}-{i:03d}", "product_name": name,
                     "category": cat, "product_family": fam,
                     "launch_date": date.fromisoformat(launch),
                     "discontinued_date": date.fromisoformat(disc) if disc else None,
                     "list_price_usd": float(price), "unit_cost_usd": round(price * cr, 2)})
    return pd.DataFrame(rows)


def build_customers(rng: np.random.Generator) -> pd.DataFrame:
    n = N_CUSTOMERS
    region = rng.choice(list(REGION_SHARE), size=n, p=list(REGION_SHARE.values()))
    country = np.array([rng.choice(REGIONS[r]) for r in region])
    segment = rng.choice(["Consumer", "Education", "Business"], size=n, p=[0.80, 0.12, 0.08])
    tier = rng.choice(["None", "Silver", "Gold", "Platinum"], size=n, p=[0.55, 0.25, 0.14, 0.06])
    signup = [START - timedelta(days=int(x)) for x in rng.integers(-500, 1500, size=n)]
    ids = np.arange(1, n + 1)
    return pd.DataFrame({
        "customer_id": ids, "segment": segment, "country": country, "region": region,
        "signup_date": signup, "loyalty_tier": tier,
        "email": [f"customer{i}@example.com" for i in ids],
        "phone": [f"+00-555-{i:07d}" for i in ids],
    })


def _daily_weights(days: list[date]) -> np.ndarray:
    w = []
    for d in days:
        x = 1.0
        if d.month in (11, 12):
            x *= 1.55 if d.month == 12 else 1.30          # holiday season
        if d.month == 9 and d.day >= 15 or d.month == 10 and d.day <= 10:
            x *= 1.35                                       # September launch window
        if d.month in (1, 2):
            x *= 0.85
        if d.weekday() >= 5:
            x *= 1.20
        fy, _, _ = _fiscal(d)
        x *= 1.0 if fy == 2025 else 1.12                    # FY2026 growth
        w.append(x)
    w = np.array(w)
    return w / w.sum()


def build_sales(rng, stores, products, customers, n_orders: int = TARGET_ORDERS) -> pd.DataFrame:
    days = [START + timedelta(days=i) for i in range((END - START).days + 1)]
    order_days = rng.choice(len(days), size=n_orders, p=_daily_weights(days))
    order_days.sort()

    cust_by_region = {r: customers.loc[customers.region == r] for r in REGIONS}
    phys = {r: stores[(stores.region == r) & (stores.store_type != "online")] for r in REGIONS}
    online = {r: int(stores[(stores.region == r) & (stores.store_type == "online")].store_id.iloc[0]) for r in REGIONS}
    prod = products.set_index("product_id")
    by_name = {row.product_name: pid for pid, row in prod.iterrows()}
    cats = list(MAIN_CATEGORY_WEIGHTS)
    cat_p = np.array(list(MAIN_CATEGORY_WEIGHTS.values()))

    def available(cat: str, d: date) -> list[int]:
        ids = []
        for pid, row in prod[prod.category == cat].iterrows():
            if row.launch_date <= d and (row.discontinued_date is None or pd.isna(row.discontinued_date) or d < row.discontinued_date):
                ids.append(pid)
        return ids

    avail_cache: dict[tuple[str, date], tuple[list[int], np.ndarray]] = {}

    def pick(cat: str, d: date) -> int:
        key = (cat, d)
        if key not in avail_cache:
            ids = available(cat, d)
            # newer launches sell more
            age = np.array([(d - prod.loc[p, "launch_date"]).days for p in ids], dtype=float)
            w = np.exp(-age / 500.0)
            if cat == "Accessory":   # evergreen: popularity, not recency
                pop = {"MagCharge Cable": 0.34, "20W Power Adapter": 0.26, "Lumen Silicone Case": 0.26,
                       "Lumen Pencil Pro": 0.08, "Lumen Keyboard Folio": 0.06}
                w = np.array([pop[prod.loc[p, "product_name"]] for p in ids])
            if cat == "Service":
                w = np.ones(len(ids))
            avail_cache[key] = (ids, w / w.sum())
        ids, w = avail_cache[key]
        return int(rng.choice(ids, p=w))

    rows = []
    order_id = 100000
    for di in order_days:
        d = days[di]
        order_id += 1
        region = rng.choice(list(REGION_SHARE), p=list(REGION_SHARE.values()))
        cpool = cust_by_region[region]
        c = cpool.iloc[int(rng.integers(len(cpool)))]
        is_online = rng.random() < 0.40
        channel = "online" if is_online else "store"
        store_id = online[region] if is_online else int(phys[region].store_id.iloc[int(rng.integers(len(phys[region])))])

        lines = []
        main_cat = str(rng.choice(cats, p=cat_p))
        lines.append(pick(main_cat, d))
        if main_cat in CAREPLUS_FOR and rng.random() < ATTACH_RATE[region]:
            lines.append(by_name[CAREPLUS_FOR[main_cat]])
        if main_cat in ("Phone", "Tablet", "Laptop") and rng.random() < 0.30:
            lines.append(pick("Accessory", d))
        if rng.random() < 0.08:
            lines.append(pick("Audio", d))

        # discount for the whole order (policy: discount_and_pricing_policy.md)
        seg = c.segment
        approval = None
        u = rng.random()
        if seg == "Consumer":
            holiday = d.month in (11, 12)
            disc = 0.0 if u < (0.70 if holiday else 0.90) else float(rng.choice([0.05, 0.10]))
            if rng.random() < 0.004:
                disc = 0.12                                   # violates the 10% consumer cap
        elif seg == "Education":
            disc = 0.10 if u < 0.90 else (0.0 if u < 0.95 else float(rng.choice([0.12, 0.15])))
        else:
            disc = float(rng.choice([0.0, 0.05, 0.10, 0.15], p=[0.35, 0.25, 0.25, 0.15]))
            if rng.random() < 0.12:
                disc = float(rng.choice([0.20, 0.25]))
                if rng.random() < 0.85:
                    approval = f"APR-{order_id}"
            if rng.random() < 0.006:
                disc, approval = 0.30, f"APR-{order_id}"     # above the 25% hard ceiling

        for ln, pid in enumerate(lines, start=1):
            p = prod.loc[pid]
            if seg == "Business" and p.category in ("Phone", "Laptop", "Tablet"):
                qty = int(rng.integers(1, 11))
            elif p.category == "Accessory":
                qty = int(rng.integers(1, 4))
            else:
                qty = 1
            gross = qty * p.list_price_usd
            rows.append({
                "order_id": order_id, "line_number": ln, "order_date": d, "store_id": store_id,
                "customer_id": int(c.customer_id), "product_id": int(pid), "channel": channel,
                "quantity": qty, "unit_price_usd": p.list_price_usd, "discount_pct": disc,
                "discount_approval_id": approval,
                "net_amount_usd": round(gross * (1 - disc), 2),
                "cost_amount_usd": round(qty * p.unit_cost_usd, 2),
            })
    return pd.DataFrame(rows)


def build_returns(rng, sales, products, customers) -> pd.DataFrame:
    s = sales.merge(products[["product_id", "category"]], on="product_id") \
             .merge(customers[["customer_id", "loyalty_tier"]], on="customer_id")
    p_ret = s.category.map(RETURN_RATE).to_numpy()
    s = s[rng.random(len(s)) < p_ret].reset_index(drop=True)
    reasons = rng.choice(["Defective", "Changed mind", "Wrong item", "Damaged in transit"],
                         size=len(s), p=[0.30, 0.45, 0.10, 0.15])
    extended = s.loyalty_tier.isin(["Gold", "Platinum"]).to_numpy()
    u = rng.random(len(s))
    days = np.where(u < 0.95, rng.integers(1, 15, len(s)),
                    np.where(u < 0.99, rng.integers(15, 31, len(s)), rng.integers(31, 46, len(s))))
    # Gold/Platinum customers use their longer window more often
    days = np.where(extended & (rng.random(len(s)) < 0.25), rng.integers(15, 31, len(s)), days)
    rows = []
    for i, r in s.iterrows():
        qret = 1 if r.quantity == 1 else int(rng.integers(1, r.quantity + 1))
        value = round(r.net_amount_usd * qret / r.quantity, 2)
        fee = round(0.10 * value, 2) if (r.category == "Laptop" and reasons[i] == "Changed mind") else 0.0
        rd = r.order_date + timedelta(days=int(days[i]))
        rows.append({"return_id": 500000 + i, "order_id": int(r.order_id), "line_number": int(r.line_number),
                     "return_date": rd, "reason": reasons[i], "quantity_returned": qret,
                     "refund_amount_usd": round(value - fee, 2), "restocking_fee_usd": fee})
    out = pd.DataFrame(rows)
    return out[out.return_date <= END].reset_index(drop=True)


def build_shipments(rng, sales, stores) -> pd.DataFrame:
    orders = sales[sales.channel == "online"].groupby("order_id", as_index=False) \
                  .agg(order_date=("order_date", "first"), store_id=("store_id", "first"))
    orders = orders.merge(stores[["store_id", "region"]], on="store_id")
    carriers = {"Americas": ["SwiftShip", "GlobalPost"], "EMEA": ["GlobalPost", "AeroCargo"],
                "APAC": ["AeroCargo", "GlobalPost", "SwiftShip"]}
    rows = []
    for i, r in orders.iterrows():
        carrier = str(rng.choice(carriers[r.region]))
        ship = r.order_date + timedelta(days=0 if rng.random() < 0.7 else 1)
        base = {"Americas": 1, "EMEA": 2, "APAC": 2}[r.region]
        transit = base + int(rng.poisson({"Americas": 0.45, "EMEA": 0.40, "APAC": 0.9}[r.region]))
        fy, _, _ = _fiscal(r.order_date)
        if r.region == "APAC" and carrier == "AeroCargo" and fy == 2026:
            transit += int(rng.poisson(1.2))                  # FY2026 carrier delays in APAC
        if r.order_date.month == 12:
            transit += int(rng.poisson(0.4))                  # holiday congestion
        rows.append({"shipment_id": 700000 + i, "order_id": int(r.order_id), "carrier": carrier,
                     "ship_date": ship, "delivered_date": ship + timedelta(days=transit)})
    return pd.DataFrame(rows)


def build_tickets(rng, sales, products) -> pd.DataFrame:
    s = sales.merge(products[["product_id", "category"]], on="product_id")
    devices = s[s.category.isin(["Phone", "Laptop", "Tablet", "Wearable", "Audio"])]
    care_orders = set(s.loc[s.category == "Service", "order_id"])
    pick = devices.sample(n=min(24_000, len(devices) // 5), random_state=int(rng.integers(1 << 30)), replace=False).reset_index(drop=True)
    issues = {"Phone": ["Battery", "Display", "Software", "Connectivity", "Billing"],
              "Laptop": ["Battery", "Display", "Software", "Keyboard", "Billing"],
              "Tablet": ["Battery", "Display", "Software", "Billing"],
              "Wearable": ["Battery", "Software", "Connectivity", "Billing"],
              "Audio": ["Battery", "Connectivity", "Billing"]}
    rows = []
    for i, r in pick.iterrows():
        opened = r.order_date + timedelta(days=int(rng.integers(1, 400)))
        if opened > END:
            continue
        issue = str(rng.choice(issues[r.category]))
        priority = str(rng.choice(["P1", "P2", "P3"], p=[0.1, 0.35, 0.55]))
        resolve_days = int(rng.gamma(2.0, {"P1": 0.8, "P2": 1.8, "P3": 3.0}[priority]))
        resolved = opened + timedelta(days=resolve_days)
        if resolved > END or rng.random() < 0.03:
            resolved = None
        csat = None
        if resolved is not None and rng.random() < 0.70:
            base = 4.3 - 0.25 * resolve_days ** 0.5 - (0.4 if issue == "Battery" else 0)
            csat = int(np.clip(round(rng.normal(base, 0.9)), 1, 5))
        rows.append({"ticket_id": 900000 + i, "customer_id": int(r.customer_id), "product_id": int(r.product_id),
                     "order_id": int(r.order_id), "opened_date": opened, "resolved_date": resolved,
                     "channel": str(rng.choice(["chat", "phone", "store"], p=[0.5, 0.3, 0.2])),
                     "issue_category": issue, "priority": priority, "csat_score": csat,
                     "covered_by_careplus": bool(r.order_id in care_orders)})
    t = pd.DataFrame(rows)
    t["csat_score"] = t["csat_score"].astype("Int64")
    return t


DDL_ORDER = ["dim_date", "dim_region", "dim_store", "dim_product", "dim_customer",
             "fact_sales", "fact_returns", "fact_shipments", "fact_support_tickets"]


def generate(out: str | Path, seed: int = 7, n_orders: int = TARGET_ORDERS) -> dict[str, int]:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    rng = np.random.default_rng(seed)
    stores = build_stores(rng)
    products = build_products()
    customers = build_customers(rng)
    sales = build_sales(rng, stores, products, customers, n_orders)
    tables = {
        "dim_date": build_dim_date(), "dim_region": build_regions(), "dim_store": stores,
        "dim_product": products, "dim_customer": customers, "fact_sales": sales,
        "fact_returns": build_returns(rng, sales, products, customers),
        "fact_shipments": build_shipments(rng, sales, stores),
        "fact_support_tickets": build_tickets(rng, sales, products),
    }
    con = duckdb.connect(str(out))
    for name in DDL_ORDER:
        df = tables[name]
        con.register("tmp_df", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM tmp_df")
        con.unregister("tmp_df")
    con.close()
    return {k: len(v) for k, v in tables.items()}


def fingerprint(path: str | Path) -> str:
    """Content hash of every table, row-order independent. Used to test determinism."""
    con = duckdb.connect(str(path), read_only=True)
    h = hashlib.sha256()
    for t in DDL_ORDER:
        val = con.execute(f"SELECT count(*), sum(hash(t)) FROM {t} t").fetchone()
        h.update(f"{t}:{val}".encode())
    con.close()
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/warehouse.duckdb")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--orders", type=int, default=TARGET_ORDERS, help="number of orders (scale)")
    args = ap.parse_args()
    counts = generate(args.out, args.seed, args.orders)
    for k, v in counts.items():
        print(f"{k:24s} {v:>8,d}")
    print("fingerprint", fingerprint(args.out)[:16])


if __name__ == "__main__":
    main()
