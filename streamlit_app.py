import os
import streamlit as st
import requests
import pandas as pd
import plotly.express as px

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

from app.repository import (
    get_clustering_segment_distribution,
    get_churn_population_predictions,
)


@st.cache_data(ttl=60)
def load_clustering_segment_distribution() -> pd.DataFrame:
    return get_clustering_segment_distribution()


@st.cache_data(ttl=60)
def load_churn_population_predictions() -> pd.DataFrame:
    return get_churn_population_predictions()


@st.cache_data(ttl=60)
def load_drift_report() -> dict:
    response = requests.get(f"{API_URL}/monitoring/drift", timeout=30)
    response.raise_for_status()
    return response.json()


def _api_request(
    method: str,
    endpoint: str,
    payload: dict | None = None,
    timeout: int = 30,
) -> dict | None:
    try:
        response = requests.request(method, f"{API_URL}{endpoint}", json=payload, timeout=timeout)
    except Exception as e:
        st.error(f"❌ Connection error: {str(e)}")
        return None

    if response.status_code != 200:
        st.error(f"❌ Request failed ({response.status_code}): {response.text[:500]}")
        return None

    return response.json()


def _run_customer_lookup(endpoint: str, payload: dict, state_key: str) -> None:
    data = _api_request("POST", endpoint, payload=payload)
    if data is not None:
        st.session_state[state_key] = data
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
                    st.markdown(f"🏷️ **{p['description'].strip()}**")
                    st.caption(
                        f"{p['category']} · `{p['stock_code']}` · "
                        f"**£{p['unit_price']:.2f}** · {p['similarity'] * 100:.1f}% match"
                    )
                    st.write(p["why_recommended"])

    if data.get("shopping_tip"):
        st.success(f"✨ **Shopping Tip:** {data['shopping_tip']}")


def _serialize_chat_history(history: list[dict], max_messages: int = 20) -> list[dict]:
    serialized = []
    for msg in history[-max_messages:]:
        if msg["role"] == "user":
            serialized.append({"role": "user", "content": str(msg["content"])})
        else:
            data = msg["content"]
            parts = []
            if data.get("intro_message"):
                parts.append(data["intro_message"])
            recs = data.get("recommendations", [])
            if recs:
                items = ", ".join(f"{p['description']} (£{p['unit_price']:.2f})" for p in recs)
                parts.append(f"Recommended: {items}")
            if data.get("shopping_tip"):
                parts.append(f"Tip: {data['shopping_tip']}")
            content = " ".join(parts).strip()
            if content:
                serialized.append({"role": "assistant", "content": content})
    return serialized


def _render_crm_response(data: dict) -> None:
    st.markdown(data["reply"])
    trace = data.get("tool_trace", [])
    if trace:
        with st.expander(f"🔧 Tool calls ({len(trace)})", expanded=False):
            for entry in trace:
                args_str = ", ".join(f"{k}={v!r}" for k, v in entry.get("args", {}).items())
                st.markdown(f"**Step {entry['step']}** · `{entry['tool_name']}({args_str})`")
                st.json(entry["result"])


def _serialize_crm_history(history: list[dict], max_messages: int = 20) -> list[dict]:
    serialized = []
    for msg in history[-max_messages:]:
        if msg["role"] == "user":
            serialized.append({"role": "user", "content": str(msg["content"])})
        else:
            reply = str(msg["content"].get("reply", "")).strip()
            if reply:
                serialized.append({"role": "assistant", "content": reply})
    return serialized


# Initialize Session States
if "last_clustering_prediction" not in st.session_state:
    st.session_state["last_clustering_prediction"] = None

if "last_churn_prediction" not in st.session_state:
    st.session_state["last_churn_prediction"] = None

if "advisor_chat_history" not in st.session_state:
    st.session_state["advisor_chat_history"] = []

if "crm_chat_history" not in st.session_state:
    st.session_state["crm_chat_history"] = []

# Title
st.set_page_config(page_title="E-commerce ML Dashboard", layout="wide")

st.title("🛍️ E-commerce Analytics & ML Dashboard")
st.caption("Real-time Customer Segmentation & Churn Risk Analytics")

# Define Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Customer Segmentation", 
    "🔮 Churn Prediction", 
    "🛍️ Product Advisor (RAG & pgvector)",
    "📈 Model Monitoring",
    "🤖 Retention & CRM Copilot"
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

    st.subheader("📈 Segment Distribution")
    col_dist, col_chart = st.columns(2)
    with col_dist:
        st.write("Distribution of customers across segments:")
        st.dataframe(segment_df, width="stretch")
    with col_chart:
        st.write("Segment share:")
        if not segment_df.empty:
            fig_pie = px.pie(segment_df, names="label", values="count")
            st.plotly_chart(fig_pie, width="stretch")
        else:
            st.info("No segment distribution data available.")

    st.divider()

    st.subheader("🎯 Customer Segment Lookup")
    col_lookup, _ = st.columns([1, 2])
    with col_lookup:
        with st.container(border=True):
            seg_customer_id = st.text_input("Customer ID", value="17850", key="seg_customer_id")

            if st.button("Predict Segment", width="stretch"):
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


# TAB 2: CHURN PREDICTION
with tab2:
    churn_threshold = st.slider(
        "Minimum Churn Probability to Flag as High Risk",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Customers with churn probability >= threshold are classified as High Risk.",
        key="churn_threshold",
    )
    churn_pop_df = load_churn_population_predictions()
    total_customers = len(churn_pop_df)
    high_risk_df = (
        churn_pop_df[churn_pop_df["churn_probability"] >= churn_threshold]
        if not churn_pop_df.empty
        else churn_pop_df
    )
    high_risk = len(high_risk_df)
    risk_share = (high_risk / total_customers * 100.0) if total_customers > 0 else 0.0

    st.subheader("Customer Churn Overview")
    cc1, cc2 = st.columns(2)
    with cc1:
        st.metric(label="Scored Customers", value=total_customers)
    with cc2:
        st.metric(label=f"High-Risk Customers (≥ {churn_threshold:.2f})", value=f"{high_risk} ({risk_share:.1f}%)")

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
            st.plotly_chart(fig_hist, width="stretch")
        else:
            st.info("No churn population data available.")
    with col_targets:
        st.write(f"High-risk campaign target list ({high_risk} customers):")
        st.dataframe(high_risk_df, width="stretch", height=340)
        st.download_button(
            "⬇️ Download High-Risk Customers (CSV)",
            data=high_risk_df.to_csv(index=False).encode("utf-8"),
            file_name=f"high_risk_customers_threshold_{churn_threshold:.2f}.csv",
            mime="text/csv",
            width="stretch",
            disabled=high_risk_df.empty,
        )

    st.divider()

    st.subheader("🔮 Customer Churn Lookup")
    col_churn_lookup, _ = st.columns([1, 2])
    with col_churn_lookup:
        with st.container(border=True):
            churn_customer_id = st.text_input("Customer ID", value="17850", key="churn_customer_id")

            if st.button("Predict Churn Risk", width="stretch"):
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

# TAB 4: MODEL MONITORING & DRIFT
with tab4:
    st.subheader("📈 Real-time Feature Drift Monitoring")
    st.write("This panel tracks statistical drift between the original training baseline and live streamed customer metrics in BigQuery using the Kolmogorov-Smirnov (K-S) test.")

    # Trigger GET /monitoring/drift (cached 60s to avoid blocking other tabs on every rerun)
    try:
        drift_data = load_drift_report()
    except Exception as e:
        st.error(f"❌ Failed to load drift report: {str(e)}")
        drift_data = None
    if drift_data:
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
            st.dataframe(summary_df, width="stretch")

            st.divider()

            # 3. K-S Statistic visualization
            st.subheader("📊 Feature Drift Visualization")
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
            st.plotly_chart(fig_ks, width="stretch")
        else:
            st.warning("No feature metrics returned in the drift report.")


# TAB 3: PRODUCT ADVISOR CHATBOT (RAG + PGVECTOR)
with tab3:
    store_title = "GiftShop UK (Vintage Retail)"
    st.subheader(f"🛍️ Product Advisor Chatbot — {store_title}")
    st.write(f"Ask natural questions about **{store_title}**. The assistant searches catalog vector embeddings with real-time budget filtering and uses **Gemini** for personalized recommendations.")

    # Store Departments Directory
    with st.expander(f"🏪 **Explore {store_title} Departments & Catalog Specialties**", expanded=False):
        st.markdown("""
        Our boutique catalog features curated lifestyle, home styling, and gift collections:
        * 🏠 **Home Decor & Lighting**: Hanging lanterns, romantic T-light holders, wall clocks, ambient candles, decorative mirrors.
        * ☕ **Kitchen & Dining**: Regency 3-tier cakestands, vintage tea sets, ceramic mugs, cutlery, retro dining accessories.
        * 🎄 **Holiday & Seasonal**: Handcrafted Christmas decorations, paper chain kits, winter festive gifts.
        * 👝 **Storage & Accessories**: Vintage tote bags, trinket tins, vanity storage, stylish cases.
        * 🎉 **Party & Celebration**: Festive bunting, party garlands, celebration accessories, greeting supplies.
        * 🧸 **Kids & Novelty Toys**: Playful gifts, wooden toys, vintage pencil sets, children's novelties.
        """)

    col_controls, col_chat = st.columns([1, 2.5])

    with col_controls:
        with st.container(border=True):
            st.markdown("#### 🎯 Search Constraints")
            use_budget = st.toggle("Apply Maximum Budget", value=True)
            budget_max = None
            if use_budget:
                budget_max = st.slider("Max Budget (£)", min_value=5.0, max_value=100.0, value=25.0, step=5.0)
            top_k_val = st.selectbox("Products to Retrieve", [2, 3, 4, 6], index=2)

        with st.container(border=True):
            st.markdown("#### 💡 Quick Search Ideas")
            quick_query = None
            if st.button("🎄 Cozy Winter Gifts", width="stretch"):
                quick_query = "I need a warm and cozy holiday gift for a winter evening."
            if st.button("☕ Vintage Kitchenware", width="stretch"):
                quick_query = "Show me vintage retro kitchenware, tea sets, and cute dining accessories."
            if st.button("🎉 Party & Bunting", width="stretch"):
                quick_query = "What do you have for party decorations, garlands, and festive celebrations?"
            if len(st.session_state["advisor_chat_history"]) > 0:
                if st.button("🗑️ Clear Chat", width="stretch"):
                    st.session_state["advisor_chat_history"] = []
                    st.rerun()

    with col_chat:
        chat_container = st.container(height=400)

        # Display past messages
        with chat_container:
            for msg in st.session_state["advisor_chat_history"]:
                with st.chat_message(msg["role"]):
                    if msg["role"] == "user":
                        st.write(msg["content"])
                    else:
                        _render_advisor_response(msg["content"])

        # User chat input
        user_input = st.chat_input(f"Ask for product advice at {store_title}...", key="advisor_chat_input")
        active_prompt = quick_query or user_input

        if active_prompt:
            history_payload = _serialize_chat_history(st.session_state["advisor_chat_history"])
            with chat_container:
                with st.chat_message("user"):
                    st.write(active_prompt)

                with st.chat_message("assistant"):
                    with st.spinner(f"Searching {store_title} catalog and generating recommendations with Gemini..."):
                        payload = {
                            "query": active_prompt,
                            "budget_max": float(budget_max) if budget_max else None,
                            "top_k": int(top_k_val),
                            "history": history_payload,
                        }
                        data = _api_request("POST", "/rag/advisor", payload=payload, timeout=90)
                        if data:
                            st.session_state["advisor_chat_history"].append({"role": "user", "content": active_prompt})
                            st.session_state["advisor_chat_history"].append({"role": "assistant", "content": data})
                            _render_advisor_response(data)


# TAB 5: RETENTION & CRM COPILOT (MULTI-TOOL AGENT)
with tab5:
    st.subheader("🤖 Retention & CRM Copilot (Multi-Tool Agent)")
    st.write(
        "Internal analyst copilot powered by **Gemini Function Calling**. "
        "It autonomously queries your Feature Store, Clustering model, Churn model, high-risk rankings, "
        "and `pgvector` catalog — strictly read-only and zero PII."
    )

    col_crm_controls, col_crm_chat = st.columns([1, 2.5])

    with col_crm_controls:
        with st.container(border=True):
            st.markdown("#### 🧰 Connected Tools (Read-Only)")
            st.markdown(
                "- `get_high_risk_customers`\n"
                "- `get_customer_profile`\n"
                "- `predict_customer_segment`\n"
                "- `predict_customer_churn`\n"
                "- `search_product_catalog`"
            )
            st.caption("Privacy: pseudonymized `customer_id` only — no names or emails sent to the LLM.")

        with st.container(border=True):
            st.markdown("#### 💡 Quick CRM Prompts")
            crm_target_id = st.text_input(
                "Target Customer ID", value="17850", key="crm_target_customer_id"
            ).strip()
            label_id = crm_target_id or "Customer"
            crm_quick_prompt = None
            if st.button("🔥 Top 5 High-Risk Customers", width="stretch"):
                crm_quick_prompt = (
                    "Show me the top 5 highest churn-risk customers and summarize their "
                    "key behavioral risk drivers."
                )
            if st.button(f"🎯 Full 360° Analysis ({label_id})", width="stretch"):
                if not crm_target_id:
                    st.warning("Please enter a valid Customer ID.")
                else:
                    crm_quick_prompt = (
                        f"Analyze customer {crm_target_id}: fetch their profile, predict their RFM segment "
                        "and churn risk, and summarize what stands out."
                    )
            if st.button(f"✉️ Retention Email + Gift ({label_id}, < £15)", width="stretch"):
                if not crm_target_id:
                    st.warning("Please enter a valid Customer ID.")
                else:
                    crm_quick_prompt = (
                        f"Analyze customer {crm_target_id}, recommend 2 real GiftShop UK products under £15 "
                        "that fit their profile, and draft a concise retention email using {{first_name}}."
                    )
            if len(st.session_state["crm_chat_history"]) > 0:
                if st.button("🗑️ Clear Copilot Chat", width="stretch"):
                    st.session_state["crm_chat_history"] = []
                    st.rerun()

    with col_crm_chat:
        crm_chat_container = st.container(height=440)

        with crm_chat_container:
            for msg in st.session_state["crm_chat_history"]:
                with st.chat_message(msg["role"]):
                    if msg["role"] == "user":
                        st.write(msg["content"])
                    else:
                        _render_crm_response(msg["content"])

        crm_user_input = st.chat_input("Ask the Retention & CRM Copilot...", key="crm_chat_input")
        active_crm_prompt = crm_quick_prompt or crm_user_input

        if active_crm_prompt:
            crm_history_payload = _serialize_crm_history(st.session_state["crm_chat_history"])
            with crm_chat_container:
                with st.chat_message("user"):
                    st.write(active_crm_prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Running CRM Copilot & executing ML tools..."):
                        payload = {
                            "message": active_crm_prompt,
                            "history": crm_history_payload,
                        }
                        data = _api_request("POST", "/agent/crm", payload=payload, timeout=90)
                        if data:
                            st.session_state["crm_chat_history"].append({"role": "user", "content": active_crm_prompt})
                            st.session_state["crm_chat_history"].append({"role": "assistant", "content": data})
                            _render_crm_response(data)
