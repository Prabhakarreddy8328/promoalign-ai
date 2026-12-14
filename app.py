import os
import sqlite3
from datetime import datetime
import altair as alt
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="PromoAlign AI — AI-Driven Personalized Promotion and Inventory Alignment Planner",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_PATH = os.path.join("Data", "planner.db")

DEFAULT_MIN_MARGIN = 5.0
DEFAULT_MIN_STOCK = 40.0
DEFAULT_DEMAND_BOOST = 0

st.session_state.setdefault("min_margin", DEFAULT_MIN_MARGIN)
st.session_state.setdefault("min_stock", DEFAULT_MIN_STOCK)
st.session_state.setdefault("demand_boost", DEFAULT_DEMAND_BOOST)
st.session_state.setdefault("workspace_view", "Planning & Recommendations")


def _reset_guardrails() -> None:
    st.session_state["min_margin"] = DEFAULT_MIN_MARGIN
    st.session_state["min_stock"] = DEFAULT_MIN_STOCK
    st.session_state["demand_boost"] = DEFAULT_DEMAND_BOOST


# --- Clean Light SaaS Theme Styling ---
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F4F3EE;
        color: #18181B;
    }
    section[data-testid="stSidebar"] {
        background-color: #FAF9F6;
        border-right: 1px solid #E4E1D8;
    }
    .brand-mark {
        font-size: 19px;
        font-weight: 700;
        color: #111827;
        margin-bottom: 2px;
    }
    .domain-badge {
        display: inline-block;
        background-color: #EEF2FF;
        color: #3730A3;
        border: 1px solid #C7D2FE;
        font-size: 12px;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 999px;
        margin-bottom: 8px;
    }
    .kpi-box {
        background-color: #FCFBF8;
        border: 1px solid #E4E1D8;
        border-radius: 12px;
        padding: 16px 18px;
    }
    .kpi-label {
        font-size: 12px;
        font-weight: 600;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 26px;
        font-weight: 700;
        color: #111827;
        line-height: 1.2;
    }
    .kpi-hint {
        font-size: 12px;
        color: #52525B;
        margin-top: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- SQLite Approval Workflow Persistence ---
def init_db(db_path: str = DB_PATH) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS campaign_approvals (
                opp_key TEXT PRIMARY KEY,
                store_location TEXT,
                customer_segment TEXT,
                product_category TEXT,
                recommendation TEXT,
                recommended_discount_pct REAL,
                est_promo_revenue REAL,
                decision TEXT,
                reviewer_note TEXT,
                updated_at TEXT
            )
            """
        )
        conn.commit()


def load_approvals(db_path: str = DB_PATH) -> dict:
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT opp_key, decision, reviewer_note, updated_at FROM campaign_approvals"
        ).fetchall()
    return {
        r[0]: {"decision": r[1], "note": r[2] or "", "updated_at": r[3] or ""}
        for r in rows
    }


def clear_approvals(db_path: str = DB_PATH) -> None:
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM campaign_approvals")
        conn.commit()


def save_approval(
    opp_key: str,
    row: pd.Series,
    decision: str,
    note: str = "",
    db_path: str = DB_PATH,
) -> None:
    init_db(db_path)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO campaign_approvals (
                opp_key, store_location, customer_segment, product_category,
                recommendation, recommended_discount_pct, est_promo_revenue,
                decision, reviewer_note, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(opp_key) DO UPDATE SET
                recommendation = excluded.recommendation,
                recommended_discount_pct = excluded.recommended_discount_pct,
                est_promo_revenue = excluded.est_promo_revenue,
                decision = excluded.decision,
                reviewer_note = excluded.reviewer_note,
                updated_at = excluded.updated_at
            """,
            (
                opp_key,
                str(row["StoreLocation"]),
                str(row["CustomerSegment"]),
                str(row["ProductCategory"]),
                str(row["recommendation"]),
                float(row["recommended_discount_pct"]),
                float(row["est_promo_revenue"]),
                decision,
                note,
                now_str,
            ),
        )
        conn.commit()


# --- Data Preprocessing, Segmentation & Alignment Engine ---
@st.cache_data
def load_and_prepare_data(csv_source) -> pd.DataFrame:
    df = pd.read_csv(csv_source)

    if "CustomerID" in df.columns:
        df["customer_anon_id"] = (
            df["CustomerID"]
            .astype(str)
            .apply(lambda x: "CUST_" + str(abs(hash(x)) % 100000).zfill(5))
        )
    else:
        df["customer_anon_id"] = [f"CUST_{str(i).zfill(5)}" for i in range(len(df))]

    for col in [
        "AnnualIncome",
        "SpendingScore",
        "ProductPrice",
        "ProductCost",
        "Profit",
        "DiscountPercent",
        "FootTraffic",
        "InventoryLevel",
        "MarketingExpenditure",
        "CompetitorPrice",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["AnnualIncome"] = (
        df["AnnualIncome"].fillna(df["AnnualIncome"].median() if "AnnualIncome" in df.columns else 55000)
        if "AnnualIncome" in df.columns
        else pd.Series(55000, index=df.index)
    ).clip(lower=1000)

    df["SpendingScore"] = (
        df["SpendingScore"].fillna(50) if "SpendingScore" in df.columns else pd.Series(50, index=df.index)
    ).clip(0, 100)

    df["ProductPrice"] = (
        df["ProductPrice"].fillna(df["ProductPrice"].median() if "ProductPrice" in df.columns else 120.0)
        if "ProductPrice" in df.columns
        else pd.Series(120.0, index=df.index)
    ).clip(lower=1.0)

    df["ProductCost"] = (
        df["ProductCost"].fillna(df["ProductPrice"] * 0.65)
        if "ProductCost" in df.columns
        else df["ProductPrice"] * 0.65
    ).clip(lower=0.5)

    df["InventoryLevel"] = (
        df["InventoryLevel"].fillna(50) if "InventoryLevel" in df.columns else pd.Series(50, index=df.index)
    ).clip(lower=0)

    df["FootTraffic"] = (
        df["FootTraffic"].fillna(250) if "FootTraffic" in df.columns else pd.Series(250, index=df.index)
    ).clip(lower=1)

    df["DiscountPercent"] = (
        df["DiscountPercent"].fillna(0) if "DiscountPercent" in df.columns else pd.Series(0, index=df.index)
    ).clip(0, 80)

    df["CompetitorPrice"] = (
        df["CompetitorPrice"].fillna(df["ProductPrice"])
        if "CompetitorPrice" in df.columns
        else df["ProductPrice"]
    ).clip(lower=1.0)

    df["StoreLocation"] = (
        df["StoreLocation"].fillna("Unknown Location").astype(str).str.strip()
        if "StoreLocation" in df.columns
        else pd.Series("Main Store", index=df.index)
    )
    df["ProductCategory"] = (
        df["ProductCategory"].fillna("General").astype(str).str.strip()
        if "ProductCategory" in df.columns
        else pd.Series("General", index=df.index)
    )

    scaler = StandardScaler()
    scaled_seg = scaler.fit_transform(df[["AnnualIncome", "SpendingScore"]])
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(scaled_seg)

    cluster_order = (
        pd.Series(df["SpendingScore"])
        .groupby(clusters)
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    segment_names = ["High-Value Loyalists", "Growth / Deal Seekers", "Occasional / Budget Buyers"]
    cluster_map = {cid: segment_names[i] for i, cid in enumerate(cluster_order)}
    df["CustomerSegment"] = pd.Series(clusters, index=df.index).map(cluster_map)

    return df


def build_recommendations(
    df: pd.DataFrame,
    min_margin_pct: float = DEFAULT_MIN_MARGIN,
    min_safe_stock: float = DEFAULT_MIN_STOCK,
    demand_boost_pct: float = DEFAULT_DEMAND_BOOST,
) -> pd.DataFrame:
    grouped = (
        df.groupby(["StoreLocation", "CustomerSegment", "ProductCategory"], as_index=False)
        .agg(
            records=("customer_anon_id", "count"),
            avg_price=("ProductPrice", "mean"),
            avg_cost=("ProductCost", "mean"),
            avg_competitor_price=("CompetitorPrice", "mean"),
            avg_historical_discount=("DiscountPercent", "mean"),
            avg_inventory=("InventoryLevel", "mean"),
            avg_traffic=("FootTraffic", "mean"),
            avg_spend_score=("SpendingScore", "mean"),
        )
    )

    max_rec = max(grouped["records"].max(), 1)
    max_inv = max(grouped["avg_inventory"].max(), 1)
    max_trf = max(grouped["avg_traffic"].max(), 1)

    grouped["affinity_score"] = (
        0.45 * (grouped["records"] / max_rec)
        + 0.35 * (grouped["avg_spend_score"] / 100.0)
        + 0.20 * (grouped["avg_traffic"] / max_trf)
    ).round(2)

    grouped["confidence_pct"] = (grouped["affinity_score"].clip(0.45, 0.95) * 100).round(0).astype(int)
    grouped["stock_ratio"] = (grouped["avg_inventory"] / max_inv).round(2)
    grouped["base_margin_pct"] = (
        (grouped["avg_price"] - grouped["avg_cost"]) / grouped["avg_price"].clip(lower=0.01) * 100.0
    ).round(1)

    decisions, rec_discounts, post_margins = [], [], []
    est_units, est_revenue, est_profit, explanations, risk_flags, opp_keys = [], [], [], [], [], []
    stress_mult = 1.0 + (demand_boost_pct / 100.0)

    for _, row in grouped.iterrows():
        opp_key = f"{row['StoreLocation']}|{row['CustomerSegment']}|{row['ProductCategory']}"
        opp_keys.append(opp_key)

        price = row["avg_price"]
        cost = row["avg_cost"]
        comp_price = row["avg_competitor_price"]
        inv = row["avg_inventory"]
        aff = row["affinity_score"]
        base_m = row["base_margin_pct"]

        comp_gap_pct = ((price - comp_price) / max(comp_price, 0.01)) * 100.0
        if row["stock_ratio"] > 0.65 and aff >= 0.35:
            cand_disc = 20.0
        elif comp_gap_pct > 5.0:
            cand_disc = 15.0
        elif aff >= 0.45:
            cand_disc = 10.0
        else:
            cand_disc = 12.0

        promo_price = price * (1.0 - cand_disc / 100.0)
        promo_margin = ((promo_price - cost) / max(promo_price, 0.01)) * 100.0

        projected_demand = max(
            3.0,
            row["records"] * (1.0 + 0.012 * cand_disc + 0.4 * aff) * stress_mult,
        )
        units_to_clear = min(inv, round(projected_demand, 1))
        rev_est = round(units_to_clear * promo_price, 2)
        profit_est = round(units_to_clear * (promo_price - cost), 2)

        low_stock = inv < min_safe_stock
        margin_ok = promo_margin >= min_margin_pct

        if low_stock:
            decision = "Hold / Stockout Risk"
            disc_final = 0.0
            risk_txt = (
                f"Stock is {inv:.0f} units vs {min_safe_stock:.0f}-unit safety buffer — "
                f"promoting now risks store stockouts."
            )
            exp_txt = (
                f"Segment affinity is {aff:.2f} with {row['avg_traffic']:.0f} avg traffic, "
                f"but inventory is too tight to sustain promotional lift safely."
            )
        elif not margin_ok:
            capped_disc = 3.0
            capped_price = price * (1.0 - capped_disc / 100.0)
            capped_margin = ((capped_price - cost) / max(capped_price, 0.01)) * 100.0
            if capped_margin >= min_margin_pct:
                decision = "Recommend Capped Promo"
                disc_final = capped_disc
                promo_margin = capped_margin
                cap_demand = max(3.0, row["records"] * 1.15 * stress_mult)
                units_to_clear = min(inv, round(cap_demand, 1))
                rev_est = round(units_to_clear * capped_price, 2)
                profit_est = round(units_to_clear * (capped_price - cost), 2)
                risk_txt = (
                    f"Discount capped at {capped_disc:.0f}% to keep post-promo margin at "
                    f"{promo_margin:.1f}% (>= {min_margin_pct:.1f}% target)."
                )
                exp_txt = (
                    f"Avg price (${price:.2f}) vs competitor (${comp_price:.2f}) allows a small "
                    f"capped offer while protecting margin."
                )
            else:
                decision = "Block Promo (Margin Risk)"
                disc_final = 0.0
                risk_txt = (
                    f"Base margin is {base_m:.1f}%, below the {min_margin_pct:.1f}% margin floor — "
                    f"discounting would hurt profitability."
                )
                exp_txt = (
                    f"Avg cost (${cost:.2f}) is close to avg price (${price:.2f}), leaving "
                    f"insufficient margin headroom for a discount."
                )
        else:
            decision = "Recommend Promo"
            disc_final = cand_disc
            risk_txt = (
                f"Healthy stock ({inv:.0f} units) and post-promo margin ({promo_margin:.1f}%) "
                f"meet all business constraints."
            )
            exp_txt = (
                f"Segment affinity ({aff:.2f}), price (${price:.2f} vs competitor ${comp_price:.2f}), "
                f"and stock levels support this offer."
            )

        decisions.append(decision)
        rec_discounts.append(disc_final)
        post_margins.append(round(promo_margin, 1))
        est_units.append(units_to_clear)
        est_revenue.append(rev_est)
        est_profit.append(profit_est)
        explanations.append(exp_txt)
        risk_flags.append(risk_txt)

    grouped["opp_key"] = opp_keys
    grouped["recommendation"] = decisions
    grouped["recommended_discount_pct"] = rec_discounts
    grouped["post_promo_margin_pct"] = post_margins
    grouped["est_units_cleared"] = est_units
    grouped["est_promo_revenue"] = est_revenue
    grouped["est_promo_profit"] = est_profit
    grouped["why_recommended"] = explanations
    grouped["operational_risk"] = risk_flags

    return grouped.sort_values(by=["affinity_score", "est_promo_revenue"], ascending=False)


# --- Sidebar Controls ---
with st.sidebar:
    st.markdown('<div class="brand-mark">PromoAlign AI</div>', unsafe_allow_html=True)
    st.caption("Domain: Retail / E-commerce")
    st.divider()

    workspace_view = st.radio(
        "Workspace Views",
        [
            "Planning & Recommendations",
            "Analytics & Segments",
            "Approved & Audit Log",
        ],
        key="workspace_view",
    )

    st.divider()
    st.markdown("**Data Source**")
    uploaded_csv = st.file_uploader("Upload Retail CSV", type=["csv"])
    default_csv = "Data/retail_data.csv"
    if uploaded_csv is not None:
        st.caption(f"Using uploaded file: `{uploaded_csv.name}`")
    else:
        st.caption("Using default dataset: `Data/retail_data.csv`")

    st.divider()
    st.markdown("**Business Constraints & Simulation**")
    min_margin = st.slider("Min Post-Promo Margin (%)", 1.0, 25.0, step=0.5, key="min_margin")
    min_stock = st.slider("Min Safe Inventory (Units)", 10.0, 150.0, step=5.0, key="min_stock")
    demand_boost = st.slider("Demand Spike Simulation (%)", 0, 100, step=10, key="demand_boost")

    b1, b2 = st.columns(2)
    b1.button("Reset Sliders", on_click=_reset_guardrails, use_container_width=True)
    if b2.button("Clear Approvals", use_container_width=True):
        clear_approvals()
        st.rerun()

if uploaded_csv is not None:
    df = load_and_prepare_data(uploaded_csv)
elif os.path.exists(default_csv):
    df = load_and_prepare_data(default_csv)
else:
    st.error("Default dataset `Data/retail_data.csv` not found. Upload a CSV file in the sidebar to begin.")
    st.stop()

rec_df = build_recommendations(
    df,
    min_margin_pct=min_margin,
    min_safe_stock=min_stock,
    demand_boost_pct=demand_boost,
)
approvals_map = load_approvals()

# --- Header & Export ---
hdr_l, hdr_r = st.columns([3.3, 1])
with hdr_l:
    st.markdown('<span class="domain-badge">PromoAlign AI · Retail / E-commerce</span>', unsafe_allow_html=True)
    st.title("AI-Driven Personalized Promotion and Inventory Alignment Planner")
    st.caption(
        "Aligns customer groups, product categories, store inventory, and margin constraints "
        "with clear explanations, risk indicators, and campaign approval support."
    )

export_df = rec_df.copy()
export_df["approval_status"] = export_df["opp_key"].map(
    lambda k: approvals_map.get(k, {}).get("decision", "Pending")
)
export_df["reviewer_note"] = export_df["opp_key"].map(
    lambda k: approvals_map.get(k, {}).get("note", "")
)

with hdr_r:
    st.write("")
    st.write("")
    st.download_button(
        label="Export Plan (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="promoalign_ai_plan.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )

# --- Planning Filters ---
f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.2, 1.4])
sel_loc = f1.selectbox("Store Location", ["All"] + sorted(rec_df["StoreLocation"].unique().tolist()))
sel_seg = f2.selectbox("Customer Segment", ["All"] + sorted(rec_df["CustomerSegment"].unique().tolist()))
sel_cat = f3.selectbox("Product Category", ["All"] + sorted(rec_df["ProductCategory"].unique().tolist()))
status_filter = f4.selectbox(
    "Guardrail Filter",
    ["All Opportunities", "Safe / Capped Promotions", "Blocked / Risky Promotions"],
)

view_df = rec_df.copy()
if sel_loc != "All":
    view_df = view_df[view_df["StoreLocation"] == sel_loc]
if sel_seg != "All":
    view_df = view_df[view_df["CustomerSegment"] == sel_seg]
if sel_cat != "All":
    view_df = view_df[view_df["ProductCategory"] == sel_cat]
if status_filter == "Safe / Capped Promotions":
    view_df = view_df[view_df["recommendation"].str.startswith("Recommend")]
elif status_filter == "Blocked / Risky Promotions":
    view_df = view_df[~view_df["recommendation"].str.startswith("Recommend")]

safe_df = view_df[view_df["recommendation"].str.startswith("Recommend")]
approved_cnt = sum(1 for v in approvals_map.values() if v["decision"] == "Approved")
revised_cnt = sum(1 for v in approvals_map.values() if v["decision"] == "Needs Revision")
rejected_cnt = sum(1 for v in approvals_map.values() if v["decision"] == "Rejected")

# --- Impact Indicators & Recommendation Summary ---
k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    f'<div class="kpi-box"><div class="kpi-label">Evaluated Opportunities</div>'
    f'<div class="kpi-value">{len(view_df)}</div>'
    f'<div class="kpi-hint">{len(safe_df)} safe or capped offers</div></div>',
    unsafe_allow_html=True,
)
k2.markdown(
    f'<div class="kpi-box"><div class="kpi-label">Est. Promo Revenue</div>'
    f'<div class="kpi-value">${safe_df["est_promo_revenue"].sum():,.0f}</div>'
    f'<div class="kpi-hint">From constrained safe promos</div></div>',
    unsafe_allow_html=True,
)
k3.markdown(
    f'<div class="kpi-box"><div class="kpi-label">Est. Units Cleared</div>'
    f'<div class="kpi-value">{safe_df["est_units_cleared"].sum():,.0f}</div>'
    f'<div class="kpi-hint">Protected by ≥ {min_stock:.0f} unit floor</div></div>',
    unsafe_allow_html=True,
)
k4.markdown(
    f'<div class="kpi-box"><div class="kpi-label">Approval Workflow</div>'
    f'<div class="kpi-value">{approved_cnt} Approved</div>'
    f'<div class="kpi-hint">{revised_cnt} revise · {rejected_cnt} rejected</div></div>',
    unsafe_allow_html=True,
)

if len(view_df) > 0:
    counts = view_df["recommendation"].value_counts()
    st.caption("Recommendation Summary: " + "  |  ".join([f"{k}: {v}" for k, v in counts.items()]))

st.divider()

# --- Main Workspace Views ---
if workspace_view == "Planning & Recommendations":
    left_col, right_col = st.columns([2.4, 1.1])

    with left_col:
        s1, s2 = st.columns([2.2, 1])
        search_txt = s1.text_input("Search location, segment, or category", value="")
        card_limit = s2.selectbox("Display Count", ["Top 12", "Top 30", "All Matching"], index=0)

        cards_df = view_df.copy()
        if search_txt.strip():
            q = search_txt.strip().lower()
            cards_df = cards_df[
                cards_df["StoreLocation"].str.lower().str.contains(q, na=False)
                | cards_df["CustomerSegment"].str.lower().str.contains(q, na=False)
                | cards_df["ProductCategory"].str.lower().str.contains(q, na=False)
                | cards_df["recommendation"].str.lower().str.contains(q, na=False)
            ]

        if card_limit == "Top 12":
            cards_df = cards_df.head(12)
        elif card_limit == "Top 30":
            cards_df = cards_df.head(30)

        st.caption(f"Showing {len(cards_df)} of {len(view_df)} filtered recommendations.")

        for _, row in cards_df.iterrows():
            opp_key = row["opp_key"]
            saved = approvals_map.get(opp_key, {"decision": "Pending", "note": ""})
            is_safe = str(row["recommendation"]).startswith("Recommend")

            with st.container(border=True):
                c_main, c_side = st.columns([2.6, 1.4])
                with c_main:
                    st.markdown(
                        f"**{row['ProductCategory']}** — *{row['CustomerSegment']}* @ **{row['StoreLocation']}**"
                    )
                    st.markdown(
                        f"**Decision:** {row['recommendation']}  |  "
                        f"**Discount:** {row['recommended_discount_pct']:.0f}%  |  "
                        f"**Confidence:** {row['confidence_pct']}%"
                    )
                    st.write(f"**Why Recommended:** {row['why_recommended']}")
                    st.write(f"**Operational Risk:** {row['operational_risk']}")
                    note_val = st.text_input(
                        "Planner / Merchandising Note",
                        value=saved["note"],
                        key=f"p_note_{opp_key}",
                    )
                with c_side:
                    st.metric("Est. Promo Revenue", f"${row['est_promo_revenue']:,.0f}")
                    st.write(f"**Units Cleared:** {row['est_units_cleared']:.0f} (Stock: {row['avg_inventory']:.0f})")
                    st.write(f"**Post-Promo Margin:** {row['post_promo_margin_pct']:.1f}%")
                    st.write(f"**Workflow Status:** `{saved['decision']}`")

                    b_app, b_rev, b_rej = st.columns(3)
                    if b_app.button("Approve" if is_safe else "Override", key=f"p_app_{opp_key}", use_container_width=True):
                        save_approval(opp_key, row, "Approved", note_val)
                        st.rerun()
                    if b_rev.button("Revise", key=f"p_rev_{opp_key}", use_container_width=True):
                        save_approval(opp_key, row, "Needs Revision", note_val)
                        st.rerun()
                    if b_rej.button("Reject", key=f"p_rej_{opp_key}", use_container_width=True):
                        save_approval(opp_key, row, "Rejected", note_val)
                        st.rerun()

    with right_col:
        with st.container(border=True):
            st.subheader("Guardrail Split")
            donut_df = pd.DataFrame(
                {
                    "Status": ["Safe / Capped", "Blocked / Held"],
                    "Count": [len(safe_df), max(len(view_df) - len(safe_df), 0)],
                }
            )
            donut = (
                alt.Chart(donut_df)
                .mark_arc(innerRadius=52, outerRadius=80)
                .encode(
                    theta=alt.Theta("Count:Q"),
                    color=alt.Color(
                        "Status:N",
                        scale=alt.Scale(
                            domain=["Safe / Capped", "Blocked / Held"],
                            range=["#3730A3", "#E5E7EB"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Status", "Count"],
                )
                .properties(height=210)
            )
            st.altair_chart(donut, use_container_width=True)

        with st.container(border=True):
            st.subheader("Operational Risk Alerts")
            risk_rows = view_df[~view_df["recommendation"].str.startswith("Recommend")].head(5)
            if len(risk_rows) == 0:
                st.success("All current opportunities pass stock and margin guardrails.")
            else:
                for _, r_item in risk_rows.iterrows():
                    st.markdown(f"**{r_item['ProductCategory']}** ({r_item['StoreLocation']})")
                    st.caption(r_item["operational_risk"])

elif workspace_view == "Analytics & Segments":
    ch_l, ch_r = st.columns(2)
    with ch_l:
        with st.container(border=True):
            st.subheader("Recommendations by Product Category")
            if len(view_df) > 0:
                st.bar_chart(pd.crosstab(view_df["ProductCategory"], view_df["recommendation"]), use_container_width=True)
            else:
                st.info("No data for selected filter.")

    with ch_r:
        with st.container(border=True):
            st.subheader("Customer Segments (Income vs. Spending Score)")
            sample_df = df[["AnnualIncome", "SpendingScore", "CustomerSegment"]].sample(
                min(1500, len(df)), random_state=42
            )
            st.scatter_chart(
                sample_df,
                x="AnnualIncome",
                y="SpendingScore",
                color="CustomerSegment",
                use_container_width=True,
            )

    with st.container(border=True):
        st.subheader("Store Inventory vs. Post-Promo Margin")
        if len(view_df) > 0:
            loc_agg = view_df.groupby("StoreLocation", as_index=False)[
                ["avg_inventory", "post_promo_margin_pct"]
            ].mean()
            st.bar_chart(loc_agg.set_index("StoreLocation"), use_container_width=True)

else:
    st.subheader("Campaign Approval Log & Full Planning Table")
    st.dataframe(export_df, use_container_width=True)