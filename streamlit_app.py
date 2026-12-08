import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "CustomerDataWithBusinessRules_500k"
INDEX_PATH = BASE_DIR / "tmp" / "streamlit_customer_index.sqlite3"
PAGE_SIZE = 100
SQL_SERVER = "prodpowerbi"
SQL_DATABASE = "UCP"
DIM_CUSTOMER_TABLE = "dbo.DimCustomer"
DIM_CUSTOMER_ID_COLUMN = "Id"
DIM_CUSTOMER_MOBILE_COLUMN = "Mobile"


st.set_page_config(page_title="Customer Recommendation Dashboard", layout="wide")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #f4f7fb 0%, #eef3f8 100%);
}
[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stSidebar"] {
    background: #17324d;
}
[data-testid="stSidebar"] * {
    color: #f7fafc;
}
[data-testid="stSidebar"] .stTextInput input,
[data-testid="stSidebar"] .stNumberInput input,
[data-testid="stSidebar"] [data-baseweb="select"] {
    background-color: #ffffff;
    color: #17324d;
}
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #dfe7ef;
    border-left: 5px solid #1677b8;
    border-radius: 8px;
    padding: 16px;
    box-shadow: 0 3px 10px rgba(23, 50, 77, 0.08);
}
[data-testid="stMetricLabel"] {
    color: #526779;
}
[data-testid="stDataFrame"] {
    border: 1px solid #dfe7ef;
    border-radius: 8px;
    overflow: hidden;
}
.stButton button, [data-testid="stDownloadButton"] button {
    border-radius: 6px;
    background-color: #1677b8;
    color: white;
    border: none;
}
</style>
""", unsafe_allow_html=True)


def parquet_fingerprint(path: str) -> str:
    parquet_files = sorted(Path(path).rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found in {path}")

    digest = hashlib.sha256()
    for parquet_file in parquet_files:
        file_stat = parquet_file.stat()
        digest.update(parquet_file.relative_to(path).as_posix().encode("utf-8"))
        digest.update(str(file_stat.st_size).encode("ascii"))
        digest.update(str(file_stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def ensure_customer_index(path: str, fingerprint: str) -> str:
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    if INDEX_PATH.exists():
        try:
            with closing(sqlite3.connect(INDEX_PATH)) as connection:
                saved_fingerprint = connection.execute(
                    "SELECT fingerprint FROM index_metadata LIMIT 1"
                ).fetchone()
            if saved_fingerprint and saved_fingerprint[0] == fingerprint:
                return str(INDEX_PATH)
        except sqlite3.Error:
            INDEX_PATH.unlink(missing_ok=True)

    temporary_path = INDEX_PATH.with_suffix(".building.sqlite3")
    temporary_path.unlink(missing_ok=True)
    dataset = ds.dataset(path, format="parquet")
    if "CustomerId" not in dataset.schema.names:
        raise ValueError("The dataset does not contain a CustomerId column.")

    scanner = dataset.scanner(
        columns=["CustomerId"],
        batch_size=5_000,
        batch_readahead=1,
        fragment_readahead=1,
        use_threads=False,
    )

    with closing(sqlite3.connect(temporary_path)) as connection, connection:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute(
            "CREATE TABLE customer_index (customer_id TEXT PRIMARY KEY)"
        )
        connection.execute(
            "CREATE TABLE index_metadata (fingerprint TEXT NOT NULL)"
        )
        insert_sql = "INSERT OR IGNORE INTO customer_index (customer_id) VALUES (?)"

        for batch in scanner.to_batches():
            customer_ids = batch.column(
                batch.schema.get_field_index("CustomerId")
            ).to_pylist()
            rows = (
                (str(customer_id),)
                for customer_id in customer_ids
                if customer_id is not None
            )
            connection.executemany(insert_sql, rows)

        connection.execute(
            "INSERT INTO index_metadata (fingerprint) VALUES (?)",
            (fingerprint,),
        )

    temporary_path.replace(INDEX_PATH)
    return str(INDEX_PATH)


def _add_mobile_filter(connection, mobile_customer_ids: tuple | None) -> str:
    if mobile_customer_ids is None:
        return ""
    connection.execute(
        "CREATE TEMP TABLE mobile_customer_filter (customer_id TEXT PRIMARY KEY)"
    )
    connection.executemany(
        "INSERT OR IGNORE INTO mobile_customer_filter (customer_id) VALUES (?)",
        ((str(customer_id),) for customer_id in mobile_customer_ids),
    )
    return " JOIN mobile_customer_filter m ON m.customer_id = c.customer_id"


def count_customers(index_path: str, mobile_customer_ids: tuple | None) -> int:
    with closing(sqlite3.connect(index_path)) as connection:
        join_sql = _add_mobile_filter(connection, mobile_customer_ids)
        result = connection.execute(
            f"SELECT COUNT(*) FROM customer_index c{join_sql}"
        ).fetchone()
    return result[0]


def load_random_customer_ids(
    index_path: str,
    mobile_customer_ids: tuple | None,
    limit: int,
) -> tuple:
    with closing(sqlite3.connect(index_path)) as connection:
        join_sql = _add_mobile_filter(connection, mobile_customer_ids)
        rows = connection.execute(
            "SELECT c.customer_id FROM customer_index c"
            f"{join_sql} "
            "ORDER BY RANDOM() "
            "LIMIT ?",
            (limit,),
        ).fetchall()
    return tuple(row[0] for row in rows)


@st.cache_data(ttl=300, show_spinner="Loading selected customers...")
def load_customer_page(path: str, customer_ids: tuple, columns: tuple) -> pd.DataFrame:
    if not customer_ids:
        return pd.DataFrame()

    dataset = ds.dataset(path, format="parquet")
    requested_columns = list(columns)
    if "VerticalSegment" not in dataset.schema.names and "_VerticalSegment" in dataset.schema.names:
        requested_columns = [
            "_VerticalSegment" if column == "VerticalSegment" else column
            for column in requested_columns
        ]
    available_columns = [
        column for column in requested_columns if column in dataset.schema.names
    ]
    customer_id_type = dataset.schema.field("CustomerId").type
    typed_customer_ids = pa.array(customer_ids).cast(customer_id_type).to_pylist()
    table = dataset.to_table(
        columns=available_columns,
        filter=ds.field("CustomerId").isin(typed_customer_ids),
    )
    page_data = table.to_pandas()

    if "_VerticalSegment" in page_data.columns and "VerticalSegment" not in page_data.columns:
        page_data = page_data.rename(columns={"_VerticalSegment": "VerticalSegment"})

    return page_data


@st.cache_data(ttl=300, show_spinner="Searching mobile number in UCP...")
def find_customer_ids_by_mobile(mobile_number: str) -> tuple:
    import pyodbc

    installed_drivers = pyodbc.drivers()
    sql_driver = next(
        (
            name
            for name in (
                "ODBC Driver 18 for SQL Server",
                "ODBC Driver 17 for SQL Server",
            )
            if name in installed_drivers
        ),
        None,
    )
    if not sql_driver:
        raise RuntimeError(
            "Microsoft ODBC Driver 17 or 18 for SQL Server must be installed."
        )

    connection_string = (
        f"DRIVER={{{sql_driver}}};"
        f"SERVER={SQL_SERVER};"
        f"DATABASE={SQL_DATABASE};"
        "Trusted_Connection=yes;"
        "Encrypt=yes;"
        "TrustServerCertificate=yes;"
    )
    query = (
        f"SELECT DISTINCT [{DIM_CUSTOMER_ID_COLUMN}] "
        f"FROM [{DIM_CUSTOMER_TABLE.replace('.', '].[')}] "
        f"WHERE CAST([{DIM_CUSTOMER_MOBILE_COLUMN}] AS varchar(50)) = ?"
    )

    with pyodbc.connect(connection_string, timeout=10) as connection:
        rows = connection.cursor().execute(query, mobile_number).fetchall()
    return tuple(row[0] for row in rows if row[0] is not None)


st.title("Customer Recommendation Dashboard")

if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

try:
    fingerprint = parquet_fingerprint(str(DATA_PATH))
    index_path = ensure_customer_index(str(DATA_PATH), fingerprint)
except Exception as exc:
    st.error(f"Could not prepare the customer index: {exc}")
    st.stop()

st.sidebar.header("Filters")
with st.sidebar.form("mobile_search_form"):
    mobile_search_input = st.text_input("Mobile number")
    search_submitted = st.form_submit_button("Search", type="primary")

if search_submitted:
    mobile_search = mobile_search_input.strip()
    st.session_state["mobile_search_value"] = mobile_search
    if mobile_search:
        try:
            st.session_state["mobile_customer_ids"] = find_customer_ids_by_mobile(
                mobile_search
            )
        except Exception as exc:
            st.error(f"Could not search the UCP DimCustomer table: {exc}")
            st.stop()
    else:
        st.session_state.pop("mobile_customer_ids", None)

mobile_search = st.session_state.get("mobile_search_value", "")
mobile_customer_ids = (
    tuple(st.session_state.get("mobile_customer_ids", ()))
    if mobile_search
    else None
)

try:
    customer_count = count_customers(index_path, mobile_customer_ids)
except Exception as exc:
    st.error(f"Could not filter the customer index: {exc}")
    st.stop()

if customer_count == 0:
    if mobile_search:
        st.warning("No Parquet customers match that mobile number and segment.")
    else:
        st.warning("No customers match the selected filters.")
    st.stop()

randomize_requested = st.sidebar.button("Randomize customers", type="primary")
random_selection_key = (fingerprint, mobile_search, mobile_customer_ids)

if randomize_requested or st.session_state.get("random_selection_key") != random_selection_key:
    try:
        selected_ids = load_random_customer_ids(
            index_path,
            mobile_customer_ids,
            PAGE_SIZE,
        )
        st.session_state["random_selected_ids"] = selected_ids
        st.session_state["random_selection_key"] = random_selection_key
    except Exception as exc:
        st.error(f"Could not load random customers: {exc}")
        st.stop()
else:
    selected_ids = st.session_state.get("random_selected_ids", ())

if not selected_ids:
    st.warning("No random customers could be selected.")
    st.stop()

preferred_columns = (
    "CustomerId",
    "Mobile",
    "VerticalsOwned",
    "RecommendedProductId",
    "FinalRank",
    "Score",
    "support",
    "confidence",
    "lift",
    "FinalScore",
    "ProductsOwned",
)
page_data = load_customer_page(str(DATA_PATH), selected_ids, preferred_columns)
if "Rank" in page_data.columns:
    page_data = page_data.sort_values(
        ["CustomerId", "Rank"],
        na_position="last",
    )
else:
    page_data = page_data.sort_values("CustomerId", na_position="last")

col1, col2, col3 = st.columns(3)
col1.metric("Matching customers", f"{customer_count:,}")
col2.metric("Random customers", f"{len(selected_ids):,}")
col3.metric("Recommendation rows", f"{len(page_data):,}")

st.caption("Random customer sample; use Randomize customers to load another selection")
if mobile_search:
    st.caption(f"Mobile search: {mobile_search}")

visible_columns = list(page_data.columns)

st.subheader("Customer Details")

table_data = page_data[visible_columns].copy()
if "Rank" in table_data.columns:
    table_data = table_data.sort_values(["CustomerId", "Rank"], na_position="last")

column_config = {}
if "FinalScore" in table_data.columns:
    column_config["FinalScore"] = st.column_config.ProgressColumn(
        "Final Score",
        help="Higher values indicate stronger recommendations",
        min_value=0,
        max_value=100,
        format="%.2f",
    )
if "RecommendedProductId" in table_data.columns:
    column_config["RecommendedProductId"] = st.column_config.NumberColumn(
        "Product ID",
        format="%d",
    )
if "Rank" in table_data.columns:
    column_config["Rank"] = st.column_config.NumberColumn(
        "Rank",
        format="%d",
    )

st.dataframe(
    table_data,
    column_config=column_config,
    use_container_width=True,
    height=620,
    hide_index=True,
)

if "RecommendedProductId" in page_data.columns:
    product_counts = (
        page_data["RecommendedProductId"]
        .value_counts(dropna=True)
        .sort_values(ascending=False)
        .head(10)
    )
    if not product_counts.empty:
        st.subheader("Most Recommended Products on This Page")
        st.bar_chart(product_counts.rename("Recommendation rows"))

csv = page_data[visible_columns].to_csv(index=False).encode("utf-8")
st.download_button(
    "Download displayed customers",
    data=csv,
    file_name="random_customer_recommendations.csv",
    mime="text/csv",
)
