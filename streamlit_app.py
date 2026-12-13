import os
import time
import streamlit as st
import requests
import pandas as pd
import plotly.express as px

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

from app.repository import (
    get_clustering_segment_distribution,
    get_latest_clustering_predictions,
    get_churn_population_predictions,
    get_latest_churn_predictions,
)


@st.cache_data(ttl=60)
def load_clustering_segment_distribution() -> pd.DataFrame:
    return get_clustering_segment_distribution()


@st.cache_data(ttl=60)
def load_latest_clustering_predictions(limit: int = 5) -> pd.DataFrame:
    return get_latest_clustering_predictions(limit=limit)


@st.cache_data(ttl=60)
def load_churn_population_predictions() -> pd.DataFrame:
    return get_churn_population_predictions()


@st.cache_data(ttl=60)
def load_latest_churn_predictions(limit: int = 5) -> pd.DataFrame:
    return get_latest_churn_predictions(limit=limit)


def _run_customer_lookup(endpoint: str, payload: dict, state_key: str) -> None:
    try:
        response = requests.post(f"{API_URL}{endpoint}", json=payload, timeout=30)
    except Exception as e:
        st.error(f"❌ Connection error: {str(e)}")
        return

    if response.status_code != 200:
        st.error(f"❌ Prediction failed ({response.status_code}): {response.text[:500]}")
        return

    st.session_state[state_key] = response.json()
    time.sleep(1.5)
    st.cache_data.clear()
    st.rerun()


def _render_advisor_response(data: dict) -> None:
    st.write(data["intro_message"])

    recs = data.get("recommendations", [])
    if recs:
        cols = st.columns(min(len(recs), 2))
        for idx, p in enumerate(recs):
            col_target = cols[idx % len(cols)]
            with col_target:
                with st.container(border=True):
                    st.markdown(f"### 🏷️ {p['description']}")
                    st.caption(f"**Category:** {p['category']} | **Code:** `{p['stock_code']}`")
                    st.metric("Price", f"£{p['unit_price']:.2f}", delta=f"{p['similarity'] * 100:.1f}% Match")
                    st.info(f"💡 **Why Recommended:** {p['why_recommended']}")

    if data.get("shopping_tip"):
        st.success(f"✨ **Shopping Tip:** {data['shopping_tip']}")


# Initialize Session States
if "last_clustering_prediction" not in st.session_state:
    st.session_state["last_clustering_prediction"] = None

if "last_churn_prediction" not in st.session_state:
    st.session_state["last_churn_prediction"] = None

# Title
st.set_page_config(page_title="E-commerce ML Dashboard", layout="wide")

st.title("🛍️ E-commerce Analytics & ML Dashboard")
st.caption("Real-time Customer Segmentation & Churn Risk Analytics")

# Define Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Customer Segmentation", 
    "🔮 Churn Prediction", 
    "🛍️ Product Advisor (RAG & pgvector)",
    "📈 Model Monitoring"
])

# TAB 1: CUSTOMER SEGMENTATION
with tab1:
    segment_df = load_clustering_segment_distribution()
    total_segmented = int(segment_df["count"].sum()) if not segment_df.empty else 0

    st.subheader("Customer Portfolio Overview")
    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="Total Segmented Customers", value=total_segmented)
    with col2:
        st.metric(label="Active Segments", value=len(segment_df))

    st.divider()

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("📋 Latest API Predictions Logs")
        latest_df = load_latest_clustering_predictions()
        if not latest_df.empty:
            seg_cols = [
                c for c in ["customer_id", "recency", "frequency", "avg_order_value", "cluster", "label", "created_at"]
                if c in latest_df.columns
            ]
            st.dataframe(latest_df[seg_cols], use_container_width=True)
        else:
            st.info("No predictions found in the database.")

    with col_right:
        st.subheader("🎯 Customer Segment Lookup")
        with st.container(border=True):
            seg_customer_id = st.text_input("Customer ID", value="17850", key="seg_customer_id")

            if st.button("Predict Segment", use_container_width=True):
                clean_id = seg_customer_id.strip()
                if not clean_id:
                    st.warning("Please enter a valid Customer ID.")
                else:
                    _run_customer_lookup(
                        "/predict/clustering",
                        {"customer_id": clean_id},
                        "last_clustering_prediction",
                    )

            if st.session_state["last_clustering_prediction"] is not None:
                result = st.session_state["last_clustering_prediction"]
                if result.get("customer_id"):
                    st.caption(f"Customer ID: `{result['customer_id']}`")
                st.success(f"**Segment:** {result['label']}")
                st.info(f"**Cluster ID:** {result['cluster']}")

    st.divider()

    st.subheader("📈 Segment Distribution")
    col_dist, col_chart = st.columns(2)
    with col_dist:
        st.write("Distribution of customers across segments:")
        st.dataframe(segment_df, use_container_width=True)
    with col_chart:
        st.write("Segment share:")
        if not segment_df.empty:
            fig_pie = px.pie(segment_df, names="label", values="count")
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No segment distribution data available.")


# TAB 2: CHURN PREDICTION
with tab2:
    churn_threshold = st.slider(
        "Minimum Churn Probability to Flag as High Risk",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Customers with churn probability >= threshold are classified as High Risk (applies to portfolio KPIs, campaign target list, and individual API lookups).",
        key="churn_threshold",
    )
    churn_pop_df = load_churn_population_predictions()
    total_customers = len(churn_pop_df)
    high_risk_df = churn_pop_df[churn_pop_df["churn_probability"] >= churn_threshold] if not churn_pop_df.empty else churn_pop_df
    high_risk = len(high_risk_df)
    avg_churn_prob = float(churn_pop_df["churn_probability"].mean()) if not churn_pop_df.empty else 0.0
    risk_share = (high_risk / total_customers * 100.0) if total_customers > 0 else 0.0

    st.subheader("Customer Churn Overview")
    cc1, cc2, cc3 = st.columns(3)
    with cc1:
        st.metric(label="Scored Customers", value=total_customers)
    with cc2:
        st.metric(label=f"High-Risk Customers (≥ {churn_threshold:.2f})", value=f"{high_risk} ({risk_share:.1f}%)")
    with cc3:
        st.metric(label="Average Churn Risk", value=f"{avg_churn_prob * 100:.1f}%")

    st.divider()

    col_churn_left, col_churn_right = st.columns([2, 1])

    with col_churn_left:
        st.subheader("📋 Latest API Predictions Logs")
        latest_churn_df = load_latest_churn_predictions()
        if not latest_churn_df.empty:
            churn_cols = [
                c for c in [
                    "customer_id",
                    "recency",
                    "frequency",
                    "avg_order_value",
                    "spending_velocity",
                    "cancellation_rate",
                    "preferred_shopping_hour",
                    "churn_probability",
                    "is_churn",
                    "created_at",
                ]
                if c in latest_churn_df.columns
            ]
            st.dataframe(latest_churn_df[churn_cols], use_container_width=True)
        else:
            st.info("No churn predictions found in the database.")

    with col_churn_right:
        st.subheader("🔮 Customer Churn Lookup")
        with st.container(border=True):
            churn_customer_id = st.text_input("Customer ID", value="17850", key="churn_customer_id")

            if st.button("Predict Churn Risk", use_container_width=True):
                clean_id = churn_customer_id.strip()
                if not clean_id:
                    st.warning("Please enter a valid Customer ID.")
                else:
                    _run_customer_lookup(
                        "/predict/churn",
                        {"customer_id": clean_id, "threshold": churn_threshold},
                        "last_churn_prediction",
                    )

            if st.session_state["last_churn_prediction"] is not None:
                churn_res = st.session_state["last_churn_prediction"]
                if churn_res.get("customer_id"):
                    st.caption(f"Customer ID: `{churn_res['customer_id']}`")
                risk_pct = round(churn_res['churn_probability'] * 100, 1)
                
                if churn_res['is_churn'] == 1:
                    st.error(f"⚠️ **High Churn Risk!** Risk: {risk_pct}%")
                else:
                    st.success(f"✅ **Low Churn Risk** Risk: {risk_pct}%")
                st.caption(f"Threshold applied: {churn_res['threshold_applied']:.2f}")

    st.divider()

    st.subheader("📈 Churn Probability Distribution & Campaign Target List")
    col_hist, col_targets = st.columns(2)
    with col_hist:
        st.write("Probability distribution across scored customers:")
        if not churn_pop_df.empty:
            hist_df = churn_pop_df[["churn_probability"]].copy()
            hist_df["Risk Tier"] = hist_df["churn_probability"].apply(
                lambda p: "High Risk" if p >= churn_threshold else "Low Risk"
            )
            fig_hist = px.histogram(
                hist_df,
                x="churn_probability",
                color="Risk Tier",
                nbins=30,
                labels={"churn_probability": "Churn Probability"},
                color_discrete_map={"Low Risk": "#2ca02c", "High Risk": "#d62728"},
            )
            fig_hist.add_vline(
                x=churn_threshold,
                line_dash="dash",
                line_color="#d62728",
                annotation_text=f"Threshold ({churn_threshold:.2f})",
                annotation_position="top right",
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("No churn population data available.")
    with col_targets:
        st.write(f"High-risk campaign target list ({high_risk} customers):")
        st.dataframe(high_risk_df, use_container_width=True, height=340)
        st.download_button(
            "⬇️ Download High-Risk Customers (CSV)",
            data=high_risk_df.to_csv(index=False).encode("utf-8"),
            file_name=f"high_risk_customers_threshold_{churn_threshold:.2f}.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=high_risk_df.empty,
        )

# TAB 4: MODEL MONITORING & DRIFT
with tab4:
    st.subheader("📈 Real-time Feature Drift Monitoring")
    st.write("This panel tracks statistical drift between the original training baseline and live streamed customer metrics in BigQuery using the Kolmogorov-Smirnov (K-S) test.")

    # Trigger GET /monitoring/drift
    try:
        drift_resp = requests.get(f"{API_URL}/monitoring/drift", timeout=30)
        if drift_resp.status_code == 200:
            drift_data = drift_resp.json()
            
            # 1. Overall Health Badge
            drift_detected = drift_data.get("drift_detected", False)
            if drift_detected:
                st.error("🔴 **DATA DRIFT DETECTED: Retraining Required!**")
                st.info("ℹ️ Automated retraining is handled by `drift-monitor-job` (or via CLI `scripts/train_on_vertex.py`).")
            else:
                st.success("🟢 **SYSTEM STATUS HEALTHY: No Significant Drift Detected**")

            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.metric("Baseline Samples", drift_data.get("baseline_samples", 0))
            with col_m2:
                st.metric("Live Target Samples", drift_data.get("target_samples", 0))

            st.divider()

            # 2. Features metrics table
            st.subheader("📊 Feature Drift Summary Table")
            features_dict = drift_data.get("features", {})
            
            if features_dict:
                table_rows = []
                for feat, stats in features_dict.items():
                    table_rows.append({
                        "Feature": feat,
                        "K-S Statistic": round(stats["ks_statistic"], 4),
                        "p-value": f"{stats['p_value']:.4e}" if stats['p_value'] < 0.0001 else round(stats['p_value'], 4),
                        "Baseline Mean": round(stats["baseline_mean"], 2),
                        "Target Mean": round(stats["target_mean"], 2),
                        "Status": "🔴 DRIFTED" if stats["drifted"] else "🟢 Healthy"
                    })
                summary_df = pd.DataFrame(table_rows)
                st.dataframe(summary_df, use_container_width=True)

                st.divider()

                # 3. K-S Statistic & Baseline vs Live Target Mean visualizations
                st.subheader("📊 Feature Drift Visualizations")
                fig_ks = px.bar(
                    summary_df,
                    x="Feature",
                    y="K-S Statistic",
                    color="Status",
                    title="Kolmogorov-Smirnov (K-S) Statistic by Feature",
                    color_discrete_map={"🔴 DRIFTED": "#d62728", "🟢 Healthy": "#2ca02c"},
                )
                fig_ks.add_hline(
                    y=0.10,
                    line_dash="dash",
                    line_color="red",
                    annotation_text="Drift Threshold (0.10)",
                    annotation_position="top right",
                )
                st.plotly_chart(fig_ks, use_container_width=True)

                selected_feat = st.selectbox("Select a feature to compare means", list(features_dict.keys()))
                feat_stats = features_dict[selected_feat]
                means_df = pd.DataFrame([
                    {"Dataset": "Baseline (Training)", "Mean": feat_stats["baseline_mean"]},
                    {"Dataset": "Live Stream (Target)", "Mean": feat_stats["target_mean"]},
                ])
                fig_means = px.bar(
                    means_df,
                    x="Dataset",
                    y="Mean",
                    color="Dataset",
                    title=f"Baseline Mean vs Live Target Mean: {selected_feat}",
                    color_discrete_map={"Baseline (Training)": "#1f77b4", "Live Stream (Target)": "#ff7f0e"},
                )
                st.plotly_chart(fig_means, use_container_width=True)
            else:
                st.warning("No feature metrics returned in the drift report.")
        else:
            st.error(f"Failed to fetch drift report: status {drift_resp.status_code}")
            st.code(drift_resp.text)
    except Exception as e:
        st.error(f"Error fetching drift report from API: {str(e)}")


# TAB 3: PRODUCT ADVISOR CHATBOT (RAG + PGVECTOR)
with tab3:
    store_title = "GiftShop UK (Vintage Retail)"
    st.subheader(f"🛍️ Product Advisor Chatbot — {store_title}")
    st.write(f"Ask natural questions about **{store_title}**. The assistant searches catalog vector embeddings with real-time budget filtering and uses **Gemini** for personalized recommendations.")

    # Dynamic Store Departments Directory
    with st.expander(f"🏪 **Explore {store_title} Departments & Catalog Specialties**", expanded=True):
        st.markdown("""
        Our boutique catalog features curated lifestyle, home styling, and gift collections:
        * 🏠 **Home Decor & Lighting**: Hanging lanterns, romantic T-light holders, wall clocks, ambient candles, decorative mirrors.
        * ☕ **Kitchen & Dining**: Regency 3-tier cakestands, vintage tea sets, ceramic mugs, cutlery, retro dining accessories.
        * 🎄 **Holiday & Seasonal**: Handcrafted Christmas decorations, paper chain kits, winter festive gifts.
        * 👝 **Storage & Accessories**: Vintage tote bags, trinket tins, vanity storage, stylish cases.
        * 🎉 **Party & Celebration**: Festive bunting, party garlands, celebration accessories, greeting supplies.
        * 🧸 **Kids & Novelty Toys**: Playful gifts, wooden toys, vintage pencil sets, children's novelties.
        """)

    # Top search controls
    col_filters, col_presets = st.columns([1, 2])
    with col_filters:
        with st.container(border=True):
            st.markdown("#### 🎯 Search Constraints")
            use_budget = st.toggle("Apply Maximum Budget", value=True)
            budget_max = None
            if use_budget:
                budget_max = st.slider("Max Budget (£)", min_value=5.0, max_value=100.0, value=25.0, step=5.0)
            top_k_val = st.selectbox("Products to Retrieve", [2, 3, 4, 6], index=2)

    with col_presets:
        with st.container(border=True):
            st.markdown("#### 💡 Quick Search Ideas")
            col_b1, col_b2, col_b3 = st.columns(3)
            quick_query = None
            if col_b1.button("🎄 Cozy Winter Gifts", use_container_width=True):
                quick_query = "I need a warm and cozy holiday gift for a winter evening under £25."
            if col_b2.button("☕ Vintage Kitchenware", use_container_width=True):
                quick_query = "Show me vintage retro kitchenware, tea sets, and cute dining accessories."
            if col_b3.button("🎉 Party & Bunting", use_container_width=True):
                quick_query = "What do you have for party decorations, garlands, and festive celebrations?"

    # Initialize chat history
    if "advisor_chat_history" not in st.session_state:
        st.session_state["advisor_chat_history"] = []

    # Display past messages
    for msg in st.session_state["advisor_chat_history"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.write(msg["content"])
            else:
                _render_advisor_response(msg["content"])

    # User chat input
    user_input = st.chat_input(f"Ask for product advice at {store_title}...")
    active_prompt = quick_query or user_input

    if active_prompt:
        # Append and display user message
        st.session_state["advisor_chat_history"].append({"role": "user", "content": active_prompt})
        with st.chat_message("user"):
            st.write(active_prompt)

        # Query RAG Advisor Endpoint
        with st.chat_message("assistant"):
            with st.spinner(f"Searching {store_title} catalog and generating recommendations with Gemini..."):
                try:
                    payload = {
                        "query": active_prompt,
                        "budget_max": float(budget_max) if budget_max else None,
                        "top_k": int(top_k_val)
                    }
                    resp = requests.post(f"{API_URL}/rag/advisor", json=payload, timeout=60)
                    if resp.status_code == 200:
                        data = resp.json()
                        st.session_state["advisor_chat_history"].append({"role": "assistant", "content": data})
                        _render_advisor_response(data)
                    else:
                        st.error(f"Failed to fetch product advice: {resp.status_code}")
                        st.code(resp.text)
                except Exception as e:
                    st.error(f"Error communicating with RAG Advisor API: {str(e)}")
