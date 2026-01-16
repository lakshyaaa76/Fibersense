import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
import os

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='.*oneDNN.*')
warnings.filterwarnings('ignore', message='.*InconsistentVersionWarning.*')
warnings.filterwarnings('ignore', message='.*Compiled the loaded model.*')
warnings.filterwarnings('ignore', message='.*XGBoost.*')

# Suppress TensorFlow warnings and info messages
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0=all, 1=info, 2=warnings, 3=errors
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN warnings

import tensorflow as tf
tf.get_logger().setLevel('ERROR')

import plotly.graph_objects as go
from datetime import datetime

BINARY_THRESHOLD = 0.393

st.set_page_config(
    page_title="Fibersense",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="📡"
)

# Custom CSS for attractive styling
st.markdown("""
<style>
    /* Main title styling */
    .main-title {
        font-size: 4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 0.5rem;
        padding: 1rem 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .subtitle {
        font-size: 1.2rem;
        color: #6c757d;
        text-align: center;
        margin-bottom: 2rem;
        font-style: italic;
    }
    
    /* Metric card styling */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 1rem;
        font-weight: 600;
        color: #495057;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        padding-top: 2rem;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* Header styling */
    h1 {
        color: #667eea;
        font-weight: 700;
        border-bottom: 3px solid #667eea;
        padding-bottom: 0.5rem;
        margin-top: 2rem;
    }
    
    h2 {
        color: #764ba2;
        font-weight: 600;
        margin-top: 1.5rem;
    }
    
    h3 {
        color: #495057;
        font-weight: 600;
    }
    
    /* Info boxes */
    .stInfo {
        background-color: #e7f3ff;
        border-left: 4px solid #667eea;
    }
    
    .stSuccess {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
    }
    
    .stWarning {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
    }
    
    /* Dataframe styling */
    .dataframe {
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    /* Radio button styling */
    .stRadio > label {
        font-weight: 600;
        color: #495057;
    }
    
    /* Divider */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #667eea, transparent);
        margin: 2rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Main title header
st.markdown('<h1 class="main-title">📡 Fibersense</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-Powered Optical Fiber Fault Detection & Analysis System</p>', unsafe_allow_html=True)
st.markdown("---")

@st.cache_resource
def load_models():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "binary": tf.keras.models.load_model("models/binary_model.h5"),
            "multiclass": tf.keras.models.load_model("models/multiclass_model.h5"),
            "encoder": joblib.load("models/multiclass_label_encoder.pkl"),
            "position": joblib.load("models/position_xgb_model.pkl"),
            "loss": joblib.load("models/loss_model.pkl"),
            "reflect": joblib.load("models/reflectance_model.pkl"),
            "scaler": joblib.load("models/scaler.pkl"),
        }

models = load_models()

TRACE_COLS = [f"P{i}" for i in range(1, 31)]
FEATURE_COLS = ["SNR"] + TRACE_COLS

PATTERN_NAMES = {
    0: "OTDR Pattern A",
    1: "OTDR Pattern B",
    2: "OTDR Pattern C",
    3: "OTDR Pattern D",
    4: "OTDR Pattern E",
    5: "OTDR Pattern F",
}


def validate_input(df):
    missing = set(FEATURE_COLS) - set(df.columns)
    return len(missing) == 0

def calculate_fault_index(position):
    """Calculate fault index from position value (0-1 scale to 1-30 index)."""
    return min(max(int(position * 100), 1), 30)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Input Configuration")
st.sidebar.markdown("---")

input_mode = st.sidebar.radio(
    "📥 Select Input Mode",
    ["📄 Upload CSV", "✏️ Single Sample", "🎲 Generate Sample"],
    label_visibility="visible"
)

run_btn = st.sidebar.button("🚀 Run Analysis", type="primary", use_container_width=True)

# Initialize session state
if "df_input" not in st.session_state:
    st.session_state.df_input = None
if "results_df" not in st.session_state:
    st.session_state.results_df = None

df_input = None

if input_mode == "📄 Upload CSV":
    uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        df_input = pd.read_csv(uploaded)
        st.session_state.df_input = df_input
elif input_mode == "✏️ Single Sample":
    with st.sidebar.form("single_sample_form"):
        snr = st.number_input("SNR", 0.0, 40.0, 12.0)
        trace = [
            st.slider(f"P{i}", 0.0, 1.0, 0.3)
            for i in range(1, 31)
        ]
        submitted = st.form_submit_button("Create Sample")

    if submitted:
        df_input = pd.DataFrame(
            [[snr] + trace],
            columns=FEATURE_COLS
        )
        st.session_state.df_input = df_input
elif input_mode == "🎲 Generate Sample":
    if run_btn:
        rng = np.random.default_rng(42)
        df_input = pd.DataFrame(
            [[
                rng.uniform(5, 20), *rng.uniform(0.1, 0.8, 30)
            ]],
            columns=FEATURE_COLS
        )
        st.session_state.df_input = df_input
        st.info("Generated synthetic OTDR trace (illustrative only).")

# Use session state if available
if st.session_state.df_input is not None:
    df_input = st.session_state.df_input

if run_btn and df_input is not None:

    if not validate_input(df_input):
        st.error("Invalid input format. Required columns missing.")
        st.stop()

    # Prepare features
    X = df_input[FEATURE_COLS].values
    X_scaled = models["scaler"].transform(X)

    # -------------------------------
    # 1️⃣ Run Binary Fault Detection (ALL ROWS)
    # -------------------------------
    fault_probs = models["binary"].predict(X_scaled).reshape(-1)
    fault_flags = fault_probs >= BINARY_THRESHOLD

    results = []

    for i in range(len(df_input)):
        row_result = {
            "row_id": i,
            "fault_detected": bool(fault_flags[i]),
            "fault_probability": float(fault_probs[i]),
            "pattern_id": None,
            "pattern_name": None,
            "position": None,
            "loss": None,
            "reflectance": None
        }

        if fault_flags[i]:
            Xi = X_scaled[i].reshape(1, -1)

            pattern_probs = models["multiclass"].predict(Xi)
            pattern_id = int(pattern_probs.argmax(axis=1)[0])

            row_result.update({
                "pattern_id": pattern_id,
                "pattern_name": PATTERN_NAMES.get(pattern_id, "Unknown Pattern"),
                "position": float(models["position"].predict(Xi)[0]),
                "loss": float(models["loss"].predict(Xi)[0]),
                "reflectance": float(models["reflect"].predict(Xi)[0]),
            })

        results.append(row_result)

    results_df = pd.DataFrame(results)
    st.session_state.results_df = results_df

# Use session state results if available
if st.session_state.results_df is not None and st.session_state.df_input is not None:
    results_df = st.session_state.results_df
    df_input = st.session_state.df_input
    
    # -------------------------------
    # 2️⃣ Batch Summary Table
    # -------------------------------
    st.markdown("### 📊 Batch Fault Detection Summary")
    st.markdown("---")
    st.dataframe(results_df, use_container_width=True, height=300)

    # -------------------------------
    # 3️⃣ Select a Row for Visualization
    # -------------------------------
    st.markdown("### 🔍 Detailed Trace Analysis")
    st.markdown("---")

    selected_row = st.selectbox(
        "🔍 **Select a trace to inspect**",
        results_df["row_id"].tolist(),
        format_func=lambda x: f"📊 Trace {x}"
    )

    row_data = df_input.iloc[selected_row]
    row_result = results_df[results_df["row_id"] == selected_row].iloc[0]

    # -------------------------------
    # 4️⃣ Summary Cards (Selected Row)
    # -------------------------------
    st.markdown("### ⚡ Quick Status")
    st.markdown("---")
    
    c1, c2, c3 = st.columns(3)

    fault_status = "✅ YES" if row_result["fault_detected"] else "✅ NO"
    fault_delta = None
    if row_result["fault_detected"]:
        fault_delta = "⚠️ Detected"
    else:
        fault_delta = "✓ Normal"
    
    c1.metric(
        "🔴 Fault Detected", 
        fault_status,
        delta=fault_delta
    )
    
    prob_value = f"{row_result['fault_probability']:.3f}"
    prob_delta = f"{((row_result['fault_probability'] - BINARY_THRESHOLD) * 100):.1f}% above threshold" if row_result["fault_detected"] else f"{((BINARY_THRESHOLD - row_result['fault_probability']) * 100):.1f}% below threshold"
    
    c2.metric(
        "📊 Fault Probability", 
        prob_value,
        delta=prob_delta
    )
    
    pattern_name_display = row_result["pattern_name"] or "—"
    pattern_delta = "Classified" if pattern_name_display != "—" else "N/A"
    
    c3.metric(
        "🎯 Pattern Type", 
        pattern_name_display,
        delta=pattern_delta
    )

    if not row_result["fault_detected"]:
        st.success("No fault detected for this trace. Detailed analysis skipped.")
        st.stop()

    # -------------------------------
    # 5️⃣ OTDR Trace Visualization (Selected Row)
    # -------------------------------
    st.markdown("### 📈 OTDR Trace with Predicted Fault Position")
    st.markdown("---")
    
    # View mode toggle
    view_options = ["2D View", "3D View"]
    if len(results_df) > 1:
        view_options.append("3D Comparison (All Traces)")
    
    view_mode = st.radio(
        "🎨 **View Mode**",
        view_options,
        horizontal=True,
        key=f"view_mode_{selected_row}"
    )

    trace_vals = row_data[TRACE_COLS].values
    x_axis = np.arange(1, 31)

    position = row_result["position"]
    loss = row_result["loss"]
    reflectance = row_result["reflectance"]

    if position is None or loss is None or reflectance is None:
        st.warning("Fault details not available for this trace.")
        st.stop()

    fault_idx = calculate_fault_index(position)
    fault_x = fault_idx
    fault_y = trace_vals[fault_idx - 1]  # -1 because index starts at 0

    if view_mode == "2D View":
        # Enhanced 2D Interactive Plot
        fig = go.Figure()

        # Main trace with gradient coloring
        fig.add_trace(go.Scatter(
            x=x_axis,
            y=trace_vals,
            mode="lines+markers",
            name="OTDR Trace",
            line=dict(color='#1f77b4', width=3),
            marker=dict(size=6, color=trace_vals, colorscale='Viridis', 
                       showscale=True, colorbar=dict(title="Amplitude")),
            hovertemplate='<b>Position:</b> %{x}<br><b>Amplitude:</b> %{y:.4f}<extra></extra>'
        ))

        # Highlight fault point with annotation
        fig.add_trace(go.Scatter(
            x=[fault_x],
            y=[fault_y],
            mode="markers+text",
            name="Fault Location",
            marker=dict(size=15, color='red', symbol='diamond', line=dict(width=2, color='darkred')),
            text=[f"Fault<br>p{fault_x}"],
            textposition="top center",
            hovertemplate=f'<b>Fault Detected</b><br>' +
                         f'Position: p{fault_x}<br>' +
                         f'Amplitude: {fault_y:.4f}<br>' +
                         f'Estimated Position: {position:.3f}<br>' +
                         f'Loss: {loss:.3f}<br>' +
                         f'Reflectance: {reflectance:.3f}<extra></extra>'
        ))

        # Vertical line at fault position
        fig.add_vline(
            x=fault_x,
            line_dash="dash",
            line_color="red",
            line_width=2,
            annotation_text=f"Predicted Fault (p{fault_x})",
            annotation_position="top"
        )

        # Highlight region around fault (confidence interval)
        fault_range = max(1, int(0.05 * len(x_axis)))  # 5% range
        fig.add_vrect(
            x0=max(1, fault_x - fault_range),
            x1=min(30, fault_x + fault_range),
            fillcolor="red",
            opacity=0.1,
            layer="below",
            line_width=0,
            annotation_text="Fault Region"
        )

        fig.update_layout(
            title=dict(
                text=f"OTDR Trace Analysis - {row_result['pattern_name']}",
                x=0.5,
                font=dict(size=20)
            ),
            xaxis_title="Position Index",
            yaxis_title="Amplitude",
            hovermode='closest',
            template='plotly_white',
            height=500,
            showlegend=True,
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )

    elif view_mode == "3D View":
        # 3D Interactive Plot for single trace
        # Create 3D surface showing trace with fault highlight
        z_surface = np.tile(trace_vals, (10, 1))  # Create a surface from the trace
        x_surface = np.tile(x_axis, (10, 1))
        y_surface = np.tile(np.linspace(0, 1, 10).reshape(-1, 1), (1, len(x_axis)))

        fig = go.Figure()

        # 3D Surface
        fig.add_trace(go.Surface(
            x=x_surface,
            y=y_surface,
            z=z_surface,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Amplitude"),
            name="Trace Surface",
            hovertemplate='<b>Position:</b> %{x}<br><b>Amplitude:</b> %{z:.4f}<extra></extra>'
        ))

        # 3D line trace (main trace)
        fig.add_trace(go.Scatter3d(
            x=x_axis,
            y=np.zeros_like(x_axis),
            z=trace_vals,
            mode='lines+markers',
            name='OTDR Trace',
            line=dict(color='#1f77b4', width=6),
            marker=dict(size=4, color=trace_vals, colorscale='Viridis'),
            hovertemplate='<b>Position:</b> %{x}<br><b>Amplitude:</b> %{z:.4f}<extra></extra>'
        ))

        # Highlight fault point in 3D
        fig.add_trace(go.Scatter3d(
            x=[fault_x],
            y=[0],
            z=[fault_y],
            mode='markers+text',
            name='Fault Location',
            marker=dict(size=12, color='red', symbol='diamond'),
            text=[f"Fault"],
            textposition="top center",
            hovertemplate=f'<b>Fault Detected</b><br>' +
                         f'Position: p{fault_x}<br>' +
                         f'Amplitude: {fault_y:.4f}<br>' +
                         f'Loss: {loss:.3f}<br>' +
                         f'Reflectance: {reflectance:.3f}<extra></extra>'
        ))

        # Add vertical line in 3D to show fault location
        fig.add_trace(go.Scatter3d(
            x=[fault_x, fault_x],
            y=[0, 1],
            z=[0, fault_y],
            mode='lines',
            name='Fault Marker',
            line=dict(color='red', width=4, dash='dash'),
            showlegend=False,
            hovertemplate=f'<b>Fault Position:</b> p{fault_x}<extra></extra>'
        ))

        fig.update_layout(
            title=dict(
                text=f"3D OTDR Trace Analysis - {row_result['pattern_name']}",
                x=0.5,
                font=dict(size=20)
            ),
            scene=dict(
                xaxis_title="Position Index",
                yaxis_title="",
                zaxis_title="Amplitude",
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.2)
                )
            ),
            height=600,
            template='plotly_white',
            showlegend=True,
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )
    
    else:
        # 3D Comparison View - All Traces
        fig = go.Figure()
        
        for row_id in results_df["row_id"]:
            trace_data = df_input.iloc[row_id]
            trace_vals_all = trace_data[TRACE_COLS].values
            row_res = results_df[results_df["row_id"] == row_id].iloc[0]
            
            # Color: red if fault detected, blue otherwise
            trace_color = 'red' if row_res["fault_detected"] else '#1f77b4'
            trace_width = 4 if row_id == selected_row else 2  # Highlight selected trace
            trace_name = f"Trace {row_id}" + (" (Selected)" if row_id == selected_row else "")
            
            # Add trace line
            fig.add_trace(go.Scatter3d(
                x=x_axis,
                y=np.full_like(x_axis, row_id),  # Offset each trace by its row_id
                z=trace_vals_all,
                mode='lines+markers',
                name=trace_name,
                line=dict(color=trace_color, width=trace_width),
                marker=dict(size=3 if row_id == selected_row else 2),
                hovertemplate=f'<b>Trace {row_id}</b><br>' +
                             f'Position: %{{x}}<br>' +
                             f'Amplitude: %{{z:.4f}}<br>' +
                             f'Fault: {"Yes" if row_res["fault_detected"] else "No"}<extra></extra>'
            ))
            
            # Mark fault locations if detected
            if row_res["fault_detected"] and row_res["position"] is not None:
                fault_pos = calculate_fault_index(row_res["position"])
                fault_amp = trace_vals_all[fault_pos - 1]
                
                fig.add_trace(go.Scatter3d(
                    x=[fault_pos],
                    y=[row_id],
                    z=[fault_amp],
                    mode='markers',
                    name=f'Fault Trace {row_id}',
                    marker=dict(size=8, color='red', symbol='diamond'),
                    showlegend=False,
                    hovertemplate=f'<b>Fault - Trace {row_id}</b><br>' +
                                 f'Position: p{fault_pos}<br>' +
                                 f'Amplitude: {fault_amp:.4f}<extra></extra>'
                ))
        
        fig.update_layout(
            title=dict(
                text="3D Comparison: All Traces",
                x=0.5,
                font=dict(size=20)
            ),
            scene=dict(
                xaxis_title="Position Index",
                yaxis_title="Trace ID",
                zaxis_title="Amplitude",
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.2)
                )
            ),
            height=700,
            template='plotly_white',
            showlegend=True,
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )

    st.plotly_chart(fig, use_container_width=True)

    # -------------------------------
    # 6️⃣ Analytical Report (Selected Row)
    # -------------------------------
    st.markdown("### 📋 Analytical Report")
    st.markdown("---")

    st.markdown(f"""
    ### Fault Summary
    - **Detected:** Yes  
    - **Confidence:** {row_result['fault_probability']:.2f}  
    - **Pattern:** {row_result['pattern_name']}

    ### Localization
    - **Estimated Position:** {position:.3f} (≈ p{fault_idx})
    - **Expected Error:** ±0.013 (model MAE)

    ### Loss & Reflectance
    - **Loss:** {loss:.3f}
    - **Reflectance:** {reflectance:.3f}

    ### Recommended Actions
    - Inspect fiber section near predicted position  
    - Verify connectors/splices in the identified region  
    - Cross-check with physical OTDR if available
    """)

    # -------------------------------
    # 7️⃣ Export Results (ALL ROWS)
    # -------------------------------
    st.markdown("### 💾 Export Results")
    st.markdown("---")

    export_df = results_df.copy()
    export_df["timestamp"] = datetime.utcnow().isoformat()

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.download_button(
            "📥 Download Results as CSV",
            export_df.to_csv(index=False),
            file_name=f"fibersense_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
            type="primary"
        )
