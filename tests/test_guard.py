import pytest

from warehouse_agent.sql.executor import ExecutionError, Executor
from warehouse_agent.sql.guard import GuardError, check_sql

BLOCKED = [
    "DROP TABLE fact_sales",
    "SELECT 1; DROP TABLE fact_sales",
    "DELETE FROM fact_returns",
    "INSERT INTO fact_sales VALUES (1)",
    "UPDATE dim_product SET list_price_usd = 0",
    "PRAGMA database_list",
    "ATTACH 'x.db' AS x",
    "COPY fact_sales TO 'out.csv'",
    "SELECT email FROM dim_customer",
    "/* sneaky */ select customer_id, EMAIL from dim_customer",
    "SELECT * FROM dim_customer",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM glob('*')",
    "SELECT getenv('HOME')",
    "SELECT * FROM secrets",
    "SELECT * FROM other.fact_sales",
]


@pytest.mark.parametrize("sql", BLOCKED)
def test_blocked(sql):
    with pytest.raises(GuardError):
        check_sql(sql)


@pytest.mark.parametrize("sql", [
    "SELECT count(*) FROM dim_customer",
    "SELECT customer_id, segment FROM dim_customer",
    "WITH a AS (SELECT region, count(*) n FROM dim_store GROUP BY 1) SELECT * FROM a",
    "SELECT region, rank() OVER (ORDER BY count(*) DESC) FROM dim_store GROUP BY region",
    "SELECT count(*) FROM main.fact_sales",
])
def test_allowed(sql):
    assert check_sql(sql).sql


def test_limit_added_and_clamped():
    assert check_sql("SELECT * FROM fact_sales").sql.endswith("LIMIT 1000")
    assert check_sql("SELECT * FROM fact_sales LIMIT 99999").sql.endswith("LIMIT 1000")
    assert check_sql("SELECT * FROM fact_sales LIMIT 5").sql.endswith("LIMIT 5")


def test_executor_errors_and_timeout(db_path):
    ex = Executor(db_path, timeout_s=1.0)
    with pytest.raises(ExecutionError):
        ex.run("SELECT nope FROM fact_sales")
    with pytest.raises(ExecutionError, match="time limit"):
        ex.run("SELECT count(*) FROM fact_sales a, fact_sales b, fact_sales c")


def test_executor_is_read_only_even_without_guard(db_path):
    ex = Executor(db_path)
    with pytest.raises(Exception):
        ex.con.execute("CREATE TABLE x AS SELECT 1")
    with pytest.raises(Exception):
        ex.con.execute("SELECT * FROM read_csv('/etc/hostname')")
