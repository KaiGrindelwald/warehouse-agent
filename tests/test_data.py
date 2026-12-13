import duckdb

from warehouse_agent.data.catalog import CATALOG
from warehouse_agent.data.generate import _fiscal, fingerprint, generate


def connect(path):
    # same configuration as the Executor: DuckDB refuses two configs for one file in a process
    return duckdb.connect(str(path), read_only=True, config={"enable_external_access": False})


def test_generation_is_deterministic(tmp_path):
    a, b = tmp_path / "a.duckdb", tmp_path / "b.duckdb"
    generate(a, seed=3, n_orders=2_000)
    generate(b, seed=3, n_orders=2_000)
    assert fingerprint(a) == fingerprint(b)


def test_schema_matches_catalog(db_path):
    con = connect(db_path)
    for t in CATALOG:
        cols = [r[0] for r in con.execute(f"DESCRIBE {t.name}").fetchall()]
        assert cols == t.column_names, t.name


def test_referential_integrity_and_sanity(db_path):
    con = connect(db_path)
    q = lambda s: con.execute(s).fetchone()[0]
    assert q("SELECT count(*) FROM fact_sales s LEFT JOIN dim_product p USING (product_id) WHERE p.product_id IS NULL") == 0
    assert q("SELECT count(*) FROM fact_sales s LEFT JOIN dim_store st USING (store_id) WHERE st.store_id IS NULL") == 0
    assert q("SELECT count(*) FROM fact_returns r LEFT JOIN fact_sales s USING (order_id, line_number) WHERE s.order_id IS NULL") == 0
    assert q("SELECT count(*) FROM fact_shipments sh LEFT JOIN fact_sales s USING (order_id) WHERE s.order_id IS NULL") == 0
    assert q("SELECT min(net_amount_usd) FROM fact_sales") > 0
    assert q("SELECT count(*) FROM fact_shipments WHERE delivered_date < ship_date") == 0
    # products are never sold before launch or after discontinuation
    assert q("""SELECT count(*) FROM fact_sales s JOIN dim_product p USING (product_id)
                WHERE s.order_date < p.launch_date OR s.order_date >= coalesce(p.discontinued_date, DATE '9999-01-01')""") == 0
    # every online order is shipped, no store order is
    assert q("SELECT count(DISTINCT order_id) FROM fact_sales WHERE channel = 'online'") == q("SELECT count(*) FROM fact_shipments")


def test_fiscal_calendar():
    from datetime import date
    assert _fiscal(date(2025, 10, 1)) == (2026, 1, 1)
    assert _fiscal(date(2026, 9, 30)) == (2026, 4, 12)
    assert _fiscal(date(2026, 1, 15)) == (2026, 2, 4)
