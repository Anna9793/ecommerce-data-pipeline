import os
import streamlit as st
import requests
import pandas as pd
import plotly.express as px

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

from app.repository import (
    get_total_clustering_predictions,
    get_latest_clustering_predictions,
    get_clustering_segment_distribution,
    get_total_churn_predictions,
    get_average_churn_probability,
    get_latest_churn_predictions,
)


@st.cache_data(ttl=60)
def load_total_clustering_predictions() -> int:
    return get_total_clustering_predictions()


@st.cache_data(ttl=60)
def load_latest_clustering_predictions(limit: int = 10) -> pd.DataFrame:
    return get_latest_clustering_predictions(limit=limit)


@st.cache_data(ttl=60)
def load_clustering_segment_distribution() -> pd.DataFrame:
    return get_clustering_segment_distribution()


@st.cache_data(ttl=60)
def load_total_churn_predictions() -> int:
    return get_total_churn_predictions()


@st.cache_data(ttl=60)
def load_average_churn_probability() -> float:
    return get_average_churn_probability()


@st.cache_data(ttl=60)
def load_latest_churn_predictions(limit: int = 10) -> pd.DataFrame:
    return get_latest_churn_predictions(limit=limit)


def _trigger_replay(params: dict, spinner_msg: str) -> None:
    with st.spinner(spinner_msg):
        try:
            resp = requests.post(f"{API_URL}/simulate", params=params, timeout=60)
            if resp.status_code != 200:
                st.error(f"❌ Gateway returned status code {resp.status_code}")
                st.code(resp.text[:800])
                return

            data = resp.json()
            status = data.get("status")
            if status == "success":
                if "rows_replayed" in data:
                    st.success(
                        f"✅ Replayed {data['rows_replayed']} rows "
                        f"({data['window_start']} → {data['window_end']})."
                    )
                else:
                    st.success(f"✅ {data['message']}")
                st.cache_data.clear()
            elif status == "completed":
                st.info(f"ℹ️ {data['message']}")
            elif status == "reset":
                st.success(
                    f"✅ Replay reset to baseline (< {data['baseline_cutoff']}). "
                    f"Removed {data['rows_removed']} rows."
                )
                st.cache_data.clear()
            else:
                st.error(f"❌ Unexpected replay status: {data}")
        except Exception as e:
            st.error(f"❌ Connection error: {str(e)}")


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
if "last_prediction" not in st.session_state:
    st.session_state["last_prediction"] = None

if "last_churn_prediction" not in st.session_state:
    st.session_state["last_churn_prediction"] = None

# Title
st.set_page_config(page_title="E-commerce ML Dashboard", layout="wide")

# Sidebar Temporal Replay Simulator
with st.sidebar:
    st.title("🔴 Live Temporal Replay")
    st.write("Replay chronological Q4 2011 UCI retail transactions into BigQuery & Pub/Sub.")

    replay_days = st.slider("Replay Window (days)", min_value=1, max_value=30, value=7, step=1)

    if st.button("⚡ Replay Next Window", use_container_width=True):
        _trigger_replay(
            {"days": replay_days},
            f"Replaying next {replay_days}-day window to BigQuery...",
        )

    if st.button("🔄 Reset Replay to Baseline", use_container_width=True):
        _trigger_replay(
            {"reset": True},
            "Resetting BigQuery transactions to baseline...",
        )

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
    count = load_total_clustering_predictions()
    segment_df = load_clustering_segment_distribution()

    st.subheader("System Overview")
    st.metric(label="Total Segment Predictions", value=count)

    st.divider()

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("📋 Latest Predictions Logs")
        col_lim, col_seg = st.columns([1, 2])
        with col_lim:
            seg_limit = st.selectbox("Rows to display", [10, 25, 50, 100], index=0, key="seg_log_limit")
        latest_df = load_latest_clustering_predictions(seg_limit)
        if not latest_df.empty:
            with col_seg:
                selected_segment = st.selectbox(
                    "Filter by segment",
                    ["All"] + sorted(latest_df["label"].dropna().unique())
                )
            filtered_df = latest_df
            if selected_segment != "All":
                filtered_df = latest_df[latest_df["label"] == selected_segment]

            st.dataframe(
                filtered_df[[
                    "recency",
                    "frequency",
                    "avg_order_value",
                    "cluster",
                    "label",
                    "created_at"
                ]],
                use_container_width=True
            )
        else:
            st.info("No predictions found in the database.")

    with col_right:
        st.subheader("🎯 Prediction Playground")
        with st.container(border=True):
            seg_mode = st.radio(
                "Input Mode",
                ["Lookup by Customer ID (Neon)", "Manual Features"],
                horizontal=True,
                key="seg_input_mode",
            )
            seg_payload = None
            if seg_mode == "Lookup by Customer ID (Neon)":
                seg_customer_id = st.text_input("Customer ID", value="17850", key="seg_customer_id")
            else:
                recency = st.number_input("Recency (days)", min_value=0.0, value=30.0, key="seg_recency")
                frequency = st.number_input("Frequency (purchases)", min_value=1.0, value=5.0, key="seg_frequency")
                avg_order_value = st.number_input("Average Order Value (£)", min_value=0.0, value=100.0, key="seg_aov")

            if st.button("Predict Segment", use_container_width=True):
                if seg_mode == "Lookup by Customer ID (Neon)":
                    clean_id = seg_customer_id.strip()
                    if not clean_id:
                        st.warning("Please enter a valid Customer ID.")
                    else:
                        seg_payload = {"customer_id": clean_id}
                else:
                    seg_payload = {
                        "recency": recency,
                        "frequency": frequency,
                        "avg_order_value": avg_order_value,
                    }

                if seg_payload is not None:
                    try:
                        response = requests.post(f"{API_URL}/predict/clustering", json=seg_payload, timeout=30)
                        if response.status_code == 200:
                            st.session_state["last_prediction"] = response.json()
                            st.cache_data.clear()
                            st.rerun()
                        else:
                            st.error(f"❌ Prediction failed ({response.status_code}): {response.text[:500]}")
                    except Exception as e:
                        st.error(f"❌ Connection error: {str(e)}")

            if st.session_state["last_prediction"] is not None:
                result = st.session_state["last_prediction"]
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
        if not segment_df.empty:
            fig_pie = px.pie(segment_df, names="label", values="count", title="Segment Share")
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No segment distribution data available.")


# TAB 2: CHURN PREDICTION
with tab2:
    churn_count = load_total_churn_predictions()
    avg_churn_prob = load_average_churn_probability()

    st.subheader("Churn Model Overview")
    cc1, cc2 = st.columns(2)
    with cc1:
        st.metric(label="Total Churn Predictions", value=churn_count)
    with cc2:
        st.metric(label="Average Churn Risk", value=f"{round(avg_churn_prob * 100, 2)}%")

    st.divider()

    col_churn_left, col_churn_right = st.columns([2, 1])

    with col_churn_left:
        st.subheader("📋 Latest Churn Predictions Logs")
        churn_limit = st.selectbox("Rows to display", [10, 25, 50, 100], index=0, key="churn_log_limit")
        latest_churn_df = load_latest_churn_predictions(churn_limit)
        if not latest_churn_df.empty:
            st.dataframe(
                latest_churn_df[[
                    "recency",
                    "frequency",
                    "avg_order_value",
                    "spending_velocity",
                    "cancellation_rate",
                    "preferred_shopping_hour",
                    "churn_probability",
                    "is_churn",
                    "created_at"
                ]],
                use_container_width=True
            )
        else:
            st.info("No churn predictions found in the database.")

    with col_churn_right:
        st.subheader("🔮 Churn Risk Playground")
        with st.container(border=True):
            churn_mode = st.radio(
                "Input Mode",
                ["Lookup by Customer ID (Neon)", "Manual Features"],
                horizontal=True,
                key="churn_input_mode",
            )
            churn_payload = None
            if churn_mode == "Lookup by Customer ID (Neon)":
                churn_customer_id = st.text_input("Customer ID", value="17850", key="churn_customer_id")
            else:
                churn_recency = st.number_input("Recency (days since last purchase)", min_value=0.0, value=90.0, key="churn_rec")
                churn_frequency = st.number_input("Frequency (total purchases)", min_value=1.0, value=2.0, key="churn_freq")
                churn_aov = st.number_input("Average Order Value (£)", min_value=0.0, value=45.0, key="churn_val")
                churn_velocity = st.number_input("Spending Velocity (Ratio 30d/90d)", min_value=0.0, value=1.0, key="churn_vel")
                churn_canc = st.number_input("Cancellation Rate (0.0 to 1.0)", min_value=0.0, max_value=1.0, value=0.0, step=0.01, key="churn_canc")
                churn_hour = st.number_input("Preferred Shopping Hour (0-23)", min_value=0, max_value=23, value=12, key="churn_hour")

            if st.button("Predict Churn Risk", use_container_width=True):
                if churn_mode == "Lookup by Customer ID (Neon)":
                    clean_id = churn_customer_id.strip()
                    if not clean_id:
                        st.warning("Please enter a valid Customer ID.")
                    else:
                        churn_payload = {"customer_id": clean_id}
                else:
                    churn_payload = {
                        "recency": churn_recency,
                        "frequency": churn_frequency,
                        "avg_order_value": churn_aov,
                        "spending_velocity": churn_velocity,
                        "cancellation_rate": churn_canc,
                        "preferred_shopping_hour": int(churn_hour),
                    }

                if churn_payload is not None:
                    try:
                        response = requests.post(f"{API_URL}/predict/churn", json=churn_payload, timeout=30)
                        if response.status_code == 200:
                            st.session_state["last_churn_prediction"] = response.json()
                            st.cache_data.clear()
                            st.rerun()
                        else:
                            st.error(f"❌ Prediction failed ({response.status_code}): {response.text[:500]}")
                    except Exception as e:
                        st.error(f"❌ Connection error: {str(e)}")

            if st.session_state["last_churn_prediction"] is not None:
                churn_res = st.session_state["last_churn_prediction"]
                if churn_res.get("customer_id"):
                    st.caption(f"Customer ID: `{churn_res['customer_id']}`")
                risk_pct = round(churn_res['churn_probability'] * 100, 1)
                
                if churn_res['is_churn'] == 1:
                    st.error(f"⚠️ **High Churn Risk!** Risk: {risk_pct}%")
                else:
                    st.success(f"✅ **Low Churn Risk** Risk: {risk_pct}%")

        st.subheader("⚙️ Model Operations")
        with st.container(border=True):
            st.write("Trigger serverless model retraining in the cloud on GCP Vertex AI using your transactions data.")
            if st.button("⚡ Trigger Cloud Churn Retraining", use_container_width=True):
                with st.spinner("Submitting training job to Vertex AI..."):
                    try:
                        resp = requests.post(f"{API_URL}/train/churn", timeout=60)
                        if resp.status_code == 200:
                            data = resp.json()
                            console_url = data.get("console_url")
                            if console_url:
                                st.success("✅ Retraining job submitted successfully!")
                                st.markdown(f"[🔗 **Click here to monitor the job run in Vertex AI Console**]({console_url})")
                            else:
                                st.success("✅ Retraining job submitted successfully!")
                        else:
                            st.error(f"❌ Failed to submit job: {resp.text}")
                    except Exception as e:
                        st.error(f"❌ Connection error: {str(e)}")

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
                
                # Check-and-retrain button
                col_btn, col_info = st.columns([1, 2])
                with col_btn:
                    if st.button("⚡ Run Closed-Loop Check & Retrain", use_container_width=True):
                        with st.spinner("Checking drift and triggering Vertex AI CustomJob..."):
                            try:
                                retrain_resp = requests.post(f"{API_URL}/monitoring/check-and-retrain", timeout=60)
                                if retrain_resp.status_code == 200:
                                    retrain_data = retrain_resp.json()
                                    if retrain_data.get("status") == "drift_detected":
                                        st.success("🚀 Drift confirmed! Retraining job submitted successfully!")
                                        console_url = retrain_data.get("console_url")
                                        if console_url:
                                            st.markdown(f"[🔗 **Monitor Retraining Job in Vertex Console**]({console_url})")
                                    else:
                                        st.info("ℹ️ " + retrain_data.get("message"))
                                else:
                                    st.error(f"❌ Webhook call failed: {retrain_resp.text}")
                            except Exception as e:
                                st.error(f"❌ Connection error: {str(e)}")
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
