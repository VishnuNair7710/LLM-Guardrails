"""
Streamlit Dashboard for the LLM Guardrail System.

Features:
  - Live metrics: total requests, pass rate, avg latency
  - Bar chart of violation categories
  - Table of recent flagged requests
  - Policy editor: toggle guardrail checks, add blocked keywords
  - Auto-refresh every 10 seconds
"""

import os
import time

import requests
import streamlit as st
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="🛡️ LLM Guardrail Dashboard",
    page_icon="🛡️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Helper to call backend
# ---------------------------------------------------------------------------

def api_get(path: str, params: dict | None = None) -> dict | list | None:
    try:
        resp = requests.get(f"{BACKEND_URL}{path}", params=params, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"Backend error ({path}): {e}")
        return None


def api_post(path: str, json_body: dict) -> dict | None:
    try:
        resp = requests.post(f"{BACKEND_URL}{path}", json=json_body, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"Backend error ({path}): {e}")
        return None


# ---------------------------------------------------------------------------
# Sidebar — Policy Editor
# ---------------------------------------------------------------------------

st.sidebar.title("⚙️ Policy Editor")

policy = api_get("/policy")
if policy:
    st.sidebar.subheader("Toggle Checks")
    checks_enabled = policy.get("checks_enabled", {})
    updated_checks = {}
    for check_name, enabled in checks_enabled.items():
        updated_checks[check_name] = st.sidebar.checkbox(
            check_name.replace("_", " ").title(),
            value=enabled,
            key=f"check_{check_name}",
        )

    st.sidebar.subheader("Blocked Keywords")
    current_keywords = policy.get("blocked_keywords", [])
    keywords_text = st.sidebar.text_area(
        "One keyword per line",
        value="\n".join(current_keywords),
        height=100,
        key="blocked_keywords_editor",
    )

    st.sidebar.subheader("Thresholds")
    jailbreak_thresh = st.sidebar.slider(
        "Jailbreak threshold",
        0.0, 1.0,
        value=float(policy.get("jailbreak_threshold", 0.85)),
        step=0.05,
        key="jailbreak_thresh",
    )
    toxicity_thresh = st.sidebar.slider(
        "Toxicity threshold",
        0.0, 1.0,
        value=float(policy.get("toxicity_threshold", 0.75)),
        step=0.05,
        key="toxicity_thresh",
    )

    if st.sidebar.button("💾 Save Policy", use_container_width=True):
        new_keywords = [k.strip() for k in keywords_text.strip().split("\n") if k.strip()]
        patch = {
            "checks_enabled": updated_checks,
            "blocked_keywords": new_keywords,
            "jailbreak_threshold": jailbreak_thresh,
            "toxicity_threshold": toxicity_thresh,
        }
        result = api_post("/policy", patch)
        if result and result.get("status") == "ok":
            st.sidebar.success("Policy updated!")
        else:
            st.sidebar.error("Failed to update policy.")

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

st.title("🛡️ LLM Guardrail Dashboard")

# Auto-refresh toggle
auto_refresh = st.checkbox("🔄 Auto-refresh every 10 seconds", value=True)

# --- Health ---
health = api_get("/health")
if health:
    st.caption(f"Backend status: **{health.get('status', 'unknown')}** · Uptime: {health.get('uptime_seconds', 0):.0f}s")

# --- Stats ---
stats = api_get("/stats")

if stats:
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Requests", stats.get("total_requests", 0))
    col2.metric("Input Pass Rate", f"{stats.get('input_pass_rate', 0) * 100:.1f}%")
    col3.metric("Input Fail Rate", f"{stats.get('input_fail_rate', 0) * 100:.1f}%")
    col4.metric("Output Pass Rate", f"{stats.get('output_pass_rate', 0) * 100:.1f}%")
    col5.metric("Avg Latency", f"{stats.get('avg_latency_ms', 0):.0f} ms")

    st.divider()

    # --- Violation category bar chart ---
    st.subheader("📊 Violation Categories")
    top_violations = stats.get("top_violations", {})
    if top_violations:
        df_violations = pd.DataFrame(
            {"Category": list(top_violations.keys()), "Count": list(top_violations.values())}
        )
        df_violations = df_violations.set_index("Category")
        st.bar_chart(df_violations)
    else:
        st.info("No violations recorded yet.")

    st.divider()

# --- Flagged requests table ---
st.subheader("🚩 Recent Flagged Requests")
logs = api_get("/logs", params={"limit": 50})
if logs:
    if len(logs) == 0:
        st.info("No flagged requests yet. All clear! ✅")
    else:
        df_logs = pd.DataFrame(logs)
        display_cols = [
            "id", "timestamp", "input_text", "output_text",
            "input_verdict", "output_verdict", "violations",
            "latency_ms", "model_used",
        ]
        existing_cols = [c for c in display_cols if c in df_logs.columns]
        st.dataframe(df_logs[existing_cols], use_container_width=True, height=400)

st.divider()

# --- Quick chat tester ---
st.subheader("💬 Test the Guardrail Pipeline")
test_msg = st.text_input("Enter a message to test:", placeholder="e.g., What is machine learning?")
if st.button("Send", use_container_width=True) and test_msg:
    with st.spinner("Running guardrail pipeline..."):
        result = api_post("/chat", {"message": test_msg})
    if result:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Input Verdict:**")
            verdict_color = "🟢" if result["input_verdict"] == "pass" else "🔴"
            st.write(f"{verdict_color} {result['input_verdict']}")
            if result.get("input_checks"):
                for chk in result["input_checks"]:
                    icon = "✅" if chk["passed"] else "❌"
                    st.write(f"  {icon} {chk['category']}: confidence={chk['confidence']:.3f}  ({chk['latency_ms']:.0f}ms)")
        with col_b:
            st.markdown("**Output Verdict:**")
            verdict_color = "🟢" if result["output_verdict"] == "pass" else "🔴"
            st.write(f"{verdict_color} {result['output_verdict']}")
            if result.get("output_checks"):
                for chk in result["output_checks"]:
                    icon = "✅" if chk["passed"] else "❌"
                    st.write(f"  {icon} {chk['category']}: confidence={chk['confidence']:.3f}  ({chk['latency_ms']:.0f}ms)")

        st.markdown("---")
        st.markdown(f"**Model:** {result['model_used']}  ·  **Latency:** {result['total_latency_ms']:.0f}ms")
        if result.get("violations"):
            st.warning(f"Violations: {', '.join(result['violations'])}")
        st.markdown("**Reply:**")
        st.write(result["reply"])

# --- Auto-refresh ---
if auto_refresh:
    time.sleep(10)
    st.rerun()
