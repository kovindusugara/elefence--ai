import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import re
from datetime import datetime, timedelta

# Page Configuration
st.set_page_config(
    page_title="EleFence AI - Priority Patrol & Breach Forecast System",
    layout="wide",
    page_icon="🐘"
)

# Persistent Storage Files
CONFIG_FILE = "fence_configs.json"
EVENTS_FILE = "daily_sms_logs.csv"

# Default Fence Configurations (From Research Paper)
DEFAULT_FENCES = {
    "Bogan 02 (Welanwita - Foothill)": {
        "L_max": 100,
        "R_max": 322,
        "gates": ["L62", "L63", "L73", "L74", "L75", "L76", "R88", "R89", "R92", "R93", "R98", "R99", "R235", "R236"]
    },
    "PE 03 (Pannalgama-Ekgaloya - Flatland)": {
        "L_max": 252,
        "R_max": 75,
        "gates": [
            "L57", "L58", "L77", "L78", "L122", "L123", "L144", "L145", "L161", "L162",
            "L183", "L184", "L189", "L190", "L196", "L197", "L202", "L203", "L206", "L207",
            "L219", "L220", "L227", "L228", "R43", "R44", "R53", "R54"
        ]
    }
}

# Load / Save Fence Configurations
def load_configs():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    save_configs(DEFAULT_FENCES)
    return DEFAULT_FENCES

def save_configs(configs):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(configs, f, indent=4, ensure_ascii=False)

# Load / Save Daily SMS Logs
def load_events():
    if os.path.exists(EVENTS_FILE):
        return pd.read_csv(EVENTS_FILE)
    return pd.DataFrame(columns=["date", "fence_name", "sms_text"])

def save_event(date_str, fence_name, sms_text):
    df = load_events()
    # Prevent duplicate entry on the exact same date for the same fence (update instead)
    df = df[~((df["date"] == date_str) & (df["fence_name"] == fence_name))]
    new_row = pd.DataFrame([{"date": date_str, "fence_name": fence_name, "sms_text": sms_text}])
    df = pd.concat([df, new_row], ignore_index=True)
    df = df.sort_values(by="date")
    df.to_csv(EVENTS_FILE, index=False)
    return df

# Standardized SMS Syntax Parser (Section 2.2)
def parse_sms_string(sms_text):
    inward, outward, round_trip = [], [], []
    text_upper = sms_text.upper()
    
    # 1. Round-trip: (((L12))) or L(((12)))
    rt_matches = re.findall(r'\(\(\(([LR]\d+)\)\)\)|([LR])\(\(\((\d+)\)\)\)', text_upper)
    for m in rt_matches:
        round_trip.append(m[0] if m[0] else f"{m[1]}{m[2]}")
    cleaned = re.sub(r'\(\(\([LR]\d+\)\)\)|[LR]\(\(\(\d+\)\)\)', '', text_upper)
    
    # 2. Inward (Forest-to-Village): ((L12)) or L((12))
    in_matches = re.findall(r'\(\(([LR]\d+)\)\)|([LR])\(\((\d+)\)\)', cleaned)
    for m in in_matches:
        inward.append(m[0] if m[0] else f"{m[1]}{m[2]}")
    cleaned = re.sub(r'\(\([LR]\d+\)\)|[LR]\(\(\d+\)\)', '', cleaned)
    
    # 3. Outward (Village-to-Forest): L12 or R45 (excluding L0 / R0)
    out_matches = re.findall(r'\b([LR])(\d+)\b', cleaned)
    for wing, num in out_matches:
        if int(num) > 0:
            outward.append(f"{wing}{num}")
            
    return inward, outward, round_trip

# Behavioral Spatial Event Clustering (delta = 2 posts, Section 2.3)
def cluster_posts(post_list, delta=2):
    if not post_list:
        return []
    by_wing = {"L": [], "R": []}
    for p in post_list:
        by_wing[p[0]].append(int(p[1:]))
    
    clusters = []
    for wing, nums in by_wing.items():
        if not nums:
            continue
        nums = sorted(list(set(nums)))
        curr_cluster = [nums[0]]
        for n in nums[1:]:
            if n - curr_cluster[-1] <= delta + 1:
                curr_cluster.append(n)
            else:
                clusters.append((wing, curr_cluster))
                curr_cluster = [n]
        clusters.append((wing, curr_cluster))
    return clusters

# Spatio-Temporal Hawkes Process & Sector Priority Model (Section 2.4 & 3.3)
def run_hawkes_forecast(df_events, config, target_date):
    L_max = int(config["L_max"])
    R_max = int(config["R_max"])
    gates = set(config["gates"])
    
    # Continuous Post Array: Left Wing Tip -> Energizer -> Right Wing Tip
    posts = [f"L{i}" for i in range(L_max, 0, -1)] + [f"R{i}" for i in range(1, R_max + 1)]
    M = len(posts)
    post_to_idx = {p: idx for idx, p in enumerate(posts)}
    
    # Model Parameters (Section 2.4)
    tau = 14.0      # Temporal decay timescale (days)
    sigma = 12.0    # Gaussian spatial bandwidth (~210 m)
    alpha = 0.35    # Self-excitation weight
    gamma = 0.60    # Historical learning weight for adaptive baseline
    mu_0 = 0.02     # Prior uniform baseline
    
    E_matrix = np.zeros((len(df_events), M))
    total_in_clusters, total_out_clusters, total_rt_clusters = 0, 0, 0
    
    target_dt = pd.to_datetime(target_date)
    valid_days = []
    
    for _, row in df_events.iterrows():
        ev_dt = pd.to_datetime(row["date"])
        if ev_dt >= target_dt:
            continue
        valid_days.append((target_dt - ev_dt).days)
        
        in_p, out_p, rt_p = parse_sms_string(str(row["sms_text"]))
        in_c = cluster_posts(in_p)
        out_c = cluster_posts(out_p)
        rt_c = cluster_posts(rt_p)
        
        total_in_clusters += len(in_c)
        total_out_clusters += len(out_c)
        total_rt_clusters += len(rt_c)
        
        day_idx = len(valid_days) - 1
        
        # Apply Behavioral Weights (beta_herd = 1.5, beta_topple = 1.5)
        for wing, c_nums in in_c:
            weight = 1.5 if len(c_nums) >= 2 else 1.0
            for n in c_nums:
                p_name = f"{wing}{n}"
                if p_name in post_to_idx:
                    E_matrix[day_idx, post_to_idx[p_name]] += weight
                    
        for wing, c_nums in out_c:
            weight = 1.5 if len(c_nums) > 2 else 1.0
            for n in c_nums:
                p_name = f"{wing}{n}"
                if p_name in post_to_idx:
                    E_matrix[day_idx, post_to_idx[p_name]] += weight
                    
        for wing, c_nums in rt_c:
            for n in c_nums:
                p_name = f"{wing}{n}"
                if p_name in post_to_idx:
                    E_matrix[day_idx, post_to_idx[p_name]] += 1.0
                    
        # Latent Permeability Imputation across Spring Gates (z_latent)
        z_latent = abs(len(out_c) - len(in_c))
        valid_gates = [g for g in gates if g in post_to_idx]
        if z_latent > 0 and len(valid_gates) > 0:
            for g in valid_gates:
                E_matrix[day_idx, post_to_idx[g]] += (z_latent / len(valid_gates))

    # Calculate Conditional Breach Intensity
    intensity = np.full(M, (1 - gamma) * mu_0)
    if len(valid_days) > 0:
        E_sub = E_matrix[:len(valid_days), :]
        indices = np.arange(M)
        dist_matrix = np.abs(indices[:, None] - indices[None, :])
        kappa = np.exp(-(dist_matrix ** 2) / (2 * (sigma ** 2)))
        
        # Within-wing spatial kernel restriction
        wing_mask = np.array([[1 if posts[i][0] == posts[j][0] else 0 for j in range(M)] for i in range(M)])
        kappa = kappa * wing_mask
        
        # Historical Learning: Adaptive Post-Specific Baseline mu_i(t)
        spatial_sum = E_sub.sum(axis=0) @ kappa
        if spatial_sum.sum() > 0:
            mu_adaptive = (1 - gamma) * mu_0 + gamma * (spatial_sum / spatial_sum.sum())
        else:
            mu_adaptive = np.full(M, mu_0)
            
        # Short-term Temporal Excitation
        excitation = np.zeros(M)
        for s_idx, dt_days in enumerate(valid_days):
            g_t = (1.0 / tau) * np.exp(-dt_days / tau)
            excitation += (E_sub[s_idx] @ kappa) * g_t
            
        intensity = mu_adaptive + alpha * excitation

    prob = 1.0 - np.exp(-intensity)
    res_df = pd.DataFrame({
        "Post": posts,
        "Wing": ["Left Wing (L)" if p[0] == "L" else "Right Wing (R)" for p in posts],
        "Intensity": intensity,
        "Breach Probability (%)": np.round(prob * 100, 2),
        "Spring Gate": ["🚪 Gate Node" if p in gates else "-" for p in posts]
    })
    
    # Group into 500m Patrol Sectors (approx. 28 posts per 500m at 57 posts/km)
    sector_size = 28
    sectors = []
    for wing_code, max_p in [("L", L_max), ("R", R_max)]:
        for start_p in range(1, max_p + 1, sector_size):
            end_p = min(start_p + sector_size - 1, max_p)
            sec_posts = [f"{wing_code}{i}" for i in range(start_p, end_p + 1)]
            sec_sub = res_df[res_df["Post"].isin(sec_posts)]
            sec_gates = [g for g in sec_posts if g in gates]
            sectors.append({
                "Patrol Sector (500m)": f"{wing_code}{start_p} – {wing_code}{end_p}",
                "Wing": "Left Wing" if wing_code == "L" else "Right Wing",
                "Cumulative Risk Score": np.round(sec_sub["Intensity"].sum(), 3),
                "Peak Post Risk (%)": sec_sub["Breach Probability (%)"].max(),
                "Gates in Sector": ", ".join(sec_gates) if sec_gates else "None"
            })
            
    sector_df = pd.DataFrame(sectors).sort_values(by="Cumulative Risk Score", ascending=False)
    net_flux = total_out_clusters - total_in_clusters
    return res_df, sector_df, net_flux, total_in_clusters, total_out_clusters, total_rt_clusters

# --- USER INTERFACE ---
configs = load_configs()
events_df = load_events()

st.title("🐘 Predictive Electric Fence Ecological Sensor Network")
st.markdown("**Daily SMS Ingestion, Custom Fence Registration & Priority Patrol Sector Forecasting**")

# Sidebar: Select Fence OR Register a New Fence
with st.sidebar:
    st.header("1. Active Fence System")
    selected_fence = st.selectbox("Select Fence Unit:", list(configs.keys()))
    curr_config = configs[selected_fence]
    
    total_posts = curr_config['L_max'] + curr_config['R_max']
    est_km = round(total_posts / 57.0, 2)
    
    st.info(
        f"**Posts:** {total_posts}  \n"
        f"**Estimated length:** {est_km} km"
    )

    with st.expander("Register a new fence"):
        with st.form("register_fence_form"):
            new_fence_name = st.text_input("Fence name")
            new_l_max = st.number_input("Number of L-wing posts", min_value=1, value=100, step=1)
            new_r_max = st.number_input("Number of R-wing posts", min_value=1, value=100, step=1)
            new_gates_text = st.text_input(
                "Gate posts, separated by commas",
                placeholder="L12, L13, R40"
            )
            register_submitted = st.form_submit_button("Register fence")

        if register_submitted:
            fence_name = new_fence_name.strip()
            gates = list(dict.fromkeys(
                gate.strip().upper()
                for gate in new_gates_text.split(",")
                if gate.strip()
            ))

            invalid_gates = [
                gate for gate in gates
                if not re.fullmatch(r"[LR]\d+", gate)
                or int(gate[1:]) > (new_l_max if gate[0] == "L" else new_r_max)
            ]

            if not fence_name:
                st.error("Enter a name for the fence.")
            elif fence_name in configs:
                st.error("A fence with that name already exists.")
            elif invalid_gates:
                st.error("These gate posts are invalid: " + ", ".join(invalid_gates))
            else:
                configs[fence_name] = {
                    "L_max": int(new_l_max),
                    "R_max": int(new_r_max),
                    "gates": gates
                }
                save_configs(configs)
                st.success("Fence registered.")
                st.rerun()

st.subheader("Add a daily SMS log")

with st.form("sms_form", clear_on_submit=True):
    sms_date = st.date_input("Date of SMS", value=datetime.today().date())
    sms_text = st.text_area(
        "SMS message",
        placeholder="Enter the message containing fence post IDs"
    )
    sms_submitted = st.form_submit_button("Save SMS")

if sms_submitted:
    if not sms_text.strip():
        st.error("Enter an SMS message before saving.")
    else:
        events_df = save_event(
            sms_date.strftime("%Y-%m-%d"),
            selected_fence,
            sms_text.strip()
        )
        st.success("SMS saved.")

st.divider()
st.subheader("Priority patrol forecast")

target_date = st.date_input(
    "Forecast date (uses logs from earlier dates)",
    value=datetime.today().date(),
    key="forecast_date"
)

fence_events = events_df[events_df["fence_name"] == selected_fence].copy()
if not fence_events.empty:
    fence_events["date"] = pd.to_datetime(fence_events["date"], errors="coerce")
    fence_events = fence_events[
        fence_events["date"].notna()
        & (fence_events["date"] < pd.Timestamp(target_date))
    ]

results, sectors, net_flux, inward_count, outward_count, round_trip_count = (
    run_hawkes_forecast(fence_events, curr_config, target_date)
)

metric_cols = st.columns(4)
metric_cols[0].metric("Inward event clusters", inward_count)
metric_cols[1].metric("Outward event clusters", outward_count)
metric_cols[2].metric("Round-trip event clusters", round_trip_count)
metric_cols[3].metric("Net flux (outward − inward)", f"{net_flux:+d}")

st.markdown("#### Patrol sectors, highest risk first")
st.dataframe(sectors, use_container_width=True, hide_index=True)

st.markdown("#### Highest-risk posts")
top_posts = results.sort_values(
    by="Breach Probability (%)",
    ascending=False
).head(20)
st.dataframe(top_posts, use_container_width=True, hide_index=True)

with st.expander("View earlier SMS logs for this fence"):
    if fence_events.empty:
        st.info("There are no earlier SMS logs for this fence.")
    else:
        display_events = fence_events.copy()
        display_events["date"] = display_events["date"].dt.strftime("%Y-%m-%d")
        st.dataframe(
            display_events.sort_values("date", ascending=False),
            use_container_width=True,
            hide_index=True
        )

st.download_button(
    "Download all SMS logs as CSV",
    data=events_df.to_csv(index=False).encode("utf-8"),
    file_name="daily_sms_logs.csv",
    mime="text/csv"
)
