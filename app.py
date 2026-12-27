from io import BytesIO
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import streamlit as st
from svd_utils import (
    calculate_psnr,
    check_orthogonality,
    compress_image,
    compute_svd,
    energy_retained,
    load_image,
    rank_k_approx,
    split_channels,
    storage_saved,
    suggest_k,
    verify_svd,
)

# Centered layout with readable tables and a clean academic title
st.set_page_config(page_title="SVD Image Compressor", page_icon="📐", layout="centered")

# Clean white & blue styling with readable table and card typography
CUSTOM_CSS = """
<style>
.stApp { background: #F4F8FF; color: #0F2A5F; }
section[data-testid="stSidebar"] { background: #EAF2FF; border-right: 1.5px solid #BFDBFE; }
.hero {
    padding: 1.5rem 1.8rem;
    border-radius: 18px;
    background: linear-gradient(125deg, #0F2A5F 0%, #1D4ED8 60%, #3B82F6 100%);
    color: #FFFFFF;
    margin-bottom: 1.1rem;
    border-bottom: 4px solid #93C5FD;
    box-shadow: 0 10px 26px rgba(29, 78, 216, 0.2);
}
.hero h1 { color: #FFFFFF; margin: 0.25rem 0 0.3rem 0; font-size: 2rem; letter-spacing: -0.02em; }
.hero p { color: #DBEAFE; margin: 0; font-size: 0.96rem; }
.pill {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(191, 219, 254, 0.65);
    color: #FFFFFF;
    padding: 0.18rem 0.7rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    margin-right: 0.35rem;
}
.eq-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: center;
    gap: 0.55rem;
    padding: 0.85rem 1rem;
    border-radius: 14px;
    border: 1.5px solid #BFDBFE;
    background: #FFFFFF;
    margin: 0.5rem 0 1rem 0;
    color: #0F2A5F;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.mat-box { padding: 0.4rem 0.85rem; border-radius: 9px; font-weight: 700; text-align: center; }
.mat-a { background: #0F2A5F; color: #FFFFFF; }
.mat-u { background: #1D4ED8; color: #FFFFFF; }
.mat-s { background: #60A5FA; color: #0F2A5F; }
.mat-v { background: #DBEAFE; color: #0F2A5F; border: 1px solid #93C5FD; }
div[data-testid="stMetric"] {
    padding: 0.8rem 0.9rem;
    border-radius: 14px;
    border: 1.5px solid #DBEAFE;
    border-left: 4px solid #1D4ED8;
    background: #FFFFFF;
    color: #0F2A5F;
    box-shadow: 0 4px 12px rgba(29, 78, 216, 0.06);
}
div[data-testid="stMetricLabel"] p { color: #475569 !important; font-weight: 600; }
div[data-testid="stMetricValue"] { color: #0F2A5F !important; font-size: 1.45rem !important; }
div[data-testid="stDataFrame"], table { font-size: 1rem !important; }
.stButton > button, .stDownloadButton > button {
    background: #1D4ED8 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    font-weight: 600 !important;
    padding: 0.4rem 1.1rem !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #0F2A5F !important;
    color: #FFFFFF !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Table linking every function in svd_utils.py to its Module 10 syllabus topic
SYLLABUS_ROWS = [
    {"#": 1, "Function": "load_image(file)", "Syllabus Topic": "Image representation (RGB, resize to 500 px)"},
    {"#": 2, "Function": "split_channels(img)", "Syllabus Topic": "Relationship between SVD and matrices (R, G, B)"},
    {"#": 3, "Function": "compute_svd(A)", "Syllabus Topic": "Computation of SVD using NumPy"},
    {"#": 4, "Function": "rank_k_approx(U, S, Vt, k)", "Syllabus Topic": "Dimensionality reduction (A_k)"},
    {"#": 5, "Function": "compress_image(R, G, B, k)", "Syllabus Topic": "Image compression (color RGB)"},
    {"#": 6, "Function": "storage_saved(m, n, k)", "Syllabus Topic": "Image compression & storage saving"},
    {"#": 7, "Function": "calculate_psnr(original, compressed)", "Syllabus Topic": "Image compression quality (PSNR)"},
    {"#": 8, "Function": "verify_svd(A, U, S, Vt)", "Syllabus Topic": "Relationship between SVD and matrices (A = U S Vᵀ)"},
    {"#": 9, "Function": "check_orthogonality(U, Vt)", "Syllabus Topic": "Definition & properties (UᵀU = I, VᵀV = I)"},
    {"#": 10, "Function": "energy_retained(S, k)", "Syllabus Topic": "Dimensionality reduction (energy kept)"},
    {"#": 11, "Function": "suggest_k(S, target)", "Syllabus Topic": "Dimensionality reduction (choosing k)"},
]


# Build a geometric shapes sample image matching the white & blue palette
def make_shapes_image():
    y, x = np.ogrid[:360, :480]
    img = np.full((360, 480, 3), [143, 203, 231], dtype=np.uint8)
    img[0:180, 0:240] = [15, 42, 95]
    img[180:360, 240:480] = [251, 135, 0]
    circle1 = (x - 180) ** 2 + (y - 165) ** 2 <= 95 ** 2
    circle2 = (x - 320) ** 2 + (y - 165) ** 2 <= 75 ** 2
    img[circle1] = [29, 78, 216]
    img[circle2] = [255, 183, 1]
    img[245:315, 70:260] = [15, 42, 95]
    return img


# Create a built-in sample image in memory so the app works on first load
def make_sample_image(kind):
    if kind == "Color Gradient (Low Rank)":
        x = np.linspace(0, 255, 480, dtype=np.uint8)
        y = np.linspace(0, 255, 360, dtype=np.uint8)
        gx, gy = np.meshgrid(x, y)
        return np.stack([gx, gy, ((gx.astype(int) + gy.astype(int)) // 2).astype(np.uint8)], axis=2)
    if kind == "Checkerboard (Rank 2)":
        y, x = np.indices((360, 480))
        pattern = ((y // 45 + x // 45) % 2) * 235 + 15
        return np.stack([pattern, 255 - pattern, np.full_like(pattern, 160)], axis=2).astype(np.uint8)
    return make_shapes_image()


# Convert a NumPy RGB array into PNG bytes for downloading
def image_to_png_bytes(img_array):
    buffer = BytesIO()
    Image.fromarray(img_array).save(buffer, format="PNG")
    return buffer.getvalue()


# Convert a PSNR number into a beginner-friendly quality label
def quality_label(psnr):
    if psnr == float("inf"):
        return "Exact match"
    if psnr >= 40:
        return "Excellent"
    if psnr >= 30:
        return "Good"
    if psnr >= 20:
        return "Visible loss"
    return "Heavy loss"


# Wrapper calling energy_retained so the existing helper stays intact
def energy_captured(S, k):
    return energy_retained(S, k)


# Format any matrix with row 1..m, col 1..n labels and 3 decimal places
def matrix_to_table(mat):
    table = {"Row": [f"row {i + 1}" for i in range(mat.shape[0])]}
    for j in range(mat.shape[1]):
        table[f"col {j + 1}"] = [f"{mat[i, j]:.3f}" for i in range(mat.shape[0])]
    return table


# Convert an edited 3x3 table dictionary back into a NumPy float matrix
def table_to_matrix(tbl):
    cols = [tbl["col 1"], tbl["col 2"], tbl["col 3"]]
    return np.array(cols, dtype=float).T


# Display the textbook matrix factorization with the image's live sizes
def show_equation_shapes(m, n, k):
    html = (
        '<div class="eq-strip">'
        f'<div class="mat-box mat-a">A ({m}×{n})</div><span>≈</span>'
        f'<div class="mat-box mat-u">U ({m}×{k})</div><span>×</span>'
        f'<div class="mat-box mat-s">S ({k}×{k})</div><span>×</span>'
        f'<div class="mat-box mat-v">Vᵀ ({k}×{n})</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


# Add three preset buttons (90%, 95%, 99%) that update the k slider
def show_energy_buttons(S_r, max_k):
    st.write("**Quick energy target:**")
    b1, b2, b3 = st.columns(3)
    if b1.button("90%", width="stretch"):
        st.session_state["k_slider"] = min(suggest_k(S_r, 90), max_k)
    if b2.button("95%", width="stretch"):
        st.session_state["k_slider"] = min(suggest_k(S_r, 95), max_k)
    if b3.button("99%", width="stretch"):
        st.session_state["k_slider"] = min(suggest_k(S_r, 99), max_k)


# Show a row of compressed previews at k = 1, 5, 20, and 50
def show_k_strip(R, G, B, S_r, max_k):
    st.write("#### Quality Progression (k = 1, 5, 20, 50)")
    cols = st.columns(4)
    for col, val in zip(cols, [1, 5, 20, 50]):
        used_k = min(val, max_k)
        preview = compress_image(R, G, B, used_k)
        pct = energy_retained(S_r, used_k)
        col.image(preview, caption=f"k = {used_k} ({pct:.1f}% energy)", width="stretch")


# Show a simple viva-ready explanation of what changed at the chosen k
def show_explanation_box(k, max_k, saved, energy, psnr):
    psnr_text = "exact (∞ dB)" if psnr == float("inf") else f"{psnr:.2f} dB"
    st.info(
        f"**How to explain this:** We kept the top **{k} out of {max_k}** singular values "
        f"and dropped the remaining **{max_k - k}** smaller ones. "
        f"Because the first few singular values hold most of the picture's pattern, "
        f"this keeps **{energy:.2f}%** of the Red channel energy at **{psnr_text}** quality "
        f"while changing storage by **{saved:.1f}%** (positive means saved space)."
    )


# Apply clean white & blue styling to Matplotlib axes
def style_plot_axes(ax, title, xlabel, ylabel):
    ax.set_facecolor("#F4F8FF")
    ax.set_title(title, color="#0F2A5F", fontsize=11, pad=10)
    ax.set_xlabel(xlabel, color="#475569", fontsize=9)
    ax.set_ylabel(ylabel, color="#475569", fontsize=9)
    ax.tick_params(colors="#475569", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#BFDBFE")
    ax.grid(True, color="#DBEAFE", alpha=0.9)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(facecolor="#FFFFFF", edgecolor="#BFDBFE", labelcolor="#0F2A5F", fontsize=8)


# Plot singular values for R, G, B and clearly mark the chosen k
def plot_singular_values(S_r, S_g, S_b, k, use_log):
    k = max(1, min(int(k), len(S_r)))
    fig, ax = plt.subplots(figsize=(6, 3.6), facecolor="#FFFFFF")
    ax.plot(S_r, color="#DC2626", linewidth=2, label="Red")
    ax.plot(S_g, color="#16A34A", linewidth=2, label="Green")
    ax.plot(S_b, color="#1D4ED8", linewidth=2, label="Blue")
    ax.axvline(x=k - 1, color="#0F2A5F", linestyle="--", linewidth=1.8, label=f"Chosen k = {k}")
    ax.scatter([k - 1], [S_r[k - 1]], color="#0F2A5F", s=55, zorder=5)
    ax.axvspan(0, k - 1, color="#60A5FA", alpha=0.18, label="Kept")
    if use_log:
        ax.set_yscale("log")
    style_plot_axes(ax, "Singular Values σᵢ (Chosen k Marked)", "Index i", "Singular Value σᵢ")
    return fig


# Plot cumulative energy (%) kept as k grows (classic Module 10 graph)
def plot_energy_curve(S_r, k):
    k = max(1, min(int(k), len(S_r)))
    energy = (np.cumsum(S_r ** 2) / np.sum(S_r ** 2)) * 100
    fig, ax = plt.subplots(figsize=(6, 3.6), facecolor="#FFFFFF")
    ax.plot(range(1, len(energy) + 1), energy, color="#1D4ED8", linewidth=2.2)
    ax.fill_between(range(1, len(energy) + 1), energy, color="#60A5FA", alpha=0.22)
    ax.axhline(95, color="#0F2A5F", linestyle=":", linewidth=1.8, label="95% energy")
    ax.axvline(k, color="#3B82F6", linestyle="--", linewidth=1.8, label=f"k = {k}")
    ax.set_ylim(0, 103)
    style_plot_axes(ax, "Cumulative Energy Explained (Red Channel)", "k (singular values kept)", "Energy Kept (%)")
    return fig


# Plot Frobenius reconstruction error ||A - A_k|| vs k
def plot_error_vs_k(A, U, S, Vt, max_k, current_k):
    k_values = np.unique(np.linspace(1, max_k, 25, dtype=int))
    errors = []
    for val in k_values:
        errors.append(np.linalg.norm(A - rank_k_approx(U, S, Vt, val)))
    fig, ax = plt.subplots(figsize=(6, 3.6), facecolor="#FFFFFF")
    ax.plot(k_values, errors, color="#1D4ED8", linewidth=2, marker="o", markersize=4, markerfacecolor="#60A5FA")
    ax.fill_between(k_values, errors, color="#93C5FD", alpha=0.28)
    ax.axvline(min(current_k, max_k), color="#0F2A5F", linestyle="--", linewidth=1.8, label=f"k = {current_k}")
    style_plot_axes(ax, "Approximation Error ||A - A_k|| vs k", "k (singular values kept)", "Frobenius Error")
    return fig


# Compare total numbers stored: original m×n vs rank-k SVD k(m+n+1)
def plot_storage_bars(m, n, k):
    orig, comp = 3 * m * n, 3 * min(k, min(m, n)) * (m + n + 1)
    bar_color = "#1D4ED8" if comp <= orig else "#DC2626"
    fig, ax = plt.subplots(figsize=(6, 3.6), facecolor="#FFFFFF")
    bars = ax.bar(["Original\n3×(m×n)", f"SVD Rank-{k}\n3×k×(m+n+1)"], [orig, comp], color=["#0F2A5F", bar_color], width=0.5)
    ax.bar_label(bars, fmt="%d", padding=4, fontsize=9, color="#0F2A5F")
    style_plot_axes(ax, "Total Numbers Stored Comparison", "", "Scalar Values")
    return fig


# Plot pixel-by-pixel absolute error between original and compressed image
def plot_diff_heatmap(original, compressed):
    diff = np.mean(np.abs(original.astype(float) - compressed.astype(float)), axis=2)
    fig, ax = plt.subplots(figsize=(4.8, 3.6), facecolor="#FFFFFF")
    heat = ax.imshow(diff, cmap="Blues")
    cbar = fig.colorbar(heat, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#475569", labelsize=8)
    ax.set_title("Error Heatmap |Original - Compressed|", color="#0F2A5F", fontsize=11, pad=8)
    ax.axis("off")
    return fig


# Preset 3x3 matrices for the interactive Matrix Lab
MATRIX_PRESETS = {
    "General (Non-symmetric)": np.array([[3.0, 1.0, 1.0], [-1.0, 3.0, 1.0], [1.0, 2.0, 4.0]]),
    "Symmetric": np.array([[4.0, 1.0, 2.0], [1.0, 3.0, 0.0], [2.0, 0.0, 5.0]]),
    "Rank-1 Example": np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]]),
}


# Let the user edit a 3x3 matrix and verify Module 10 SVD properties
def show_matrix_lab():
    choice = st.selectbox("Pick a 3×3 matrix preset", list(MATRIX_PRESETS.keys()))
    base = MATRIX_PRESETS[choice]
    data = {"Row": ["row 1", "row 2", "row 3"], "col 1": base[:, 0], "col 2": base[:, 1], "col 3": base[:, 2]}
    fmt = st.column_config.NumberColumn(format="%.3f")
    edited = st.data_editor(data, key="lab_" + choice, hide_index=True, disabled=["Row"], column_config={"col 1": fmt, "col 2": fmt, "col 3": fmt}, width="stretch")
    A = table_to_matrix(edited)
    U, S, Vt = compute_svd(A)
    show_matrix_results(A, U, S, Vt, U @ np.diag(S) @ Vt)


# Render the 3x3 factor matrices (3 decimals, no index) and Module 10 checks
def show_matrix_results(A, U, S, Vt, rebuilt):
    for label, mat in [("U (Left singular vectors)", U), ("diag(S) (Singular values)", np.diag(S)), ("Vᵀ (Right singular vectors)", Vt), ("Rebuilt matrix: U @ diag(S) @ Vt", rebuilt)]:
        st.write(f"**{label}**")
        st.dataframe(matrix_to_table(mat), hide_index=True, row_height=38, width="stretch")
    st.write("**Orthogonality Check (UᵀU and VᵀV should equal Identity I)**")
    o1, o2 = st.columns(2)
    with o1:
        st.caption("Uᵀ × U")
        st.dataframe(matrix_to_table(U.T @ U), hide_index=True, row_height=38, width="stretch")
    with o2:
        st.caption("Vᵀ × V")
        st.dataframe(matrix_to_table(Vt @ Vt.T), hide_index=True, row_height=38, width="stretch")
    ok_svd = verify_svd(A, U, S, Vt)
    u_ok, vt_ok = check_orthogonality(U, Vt)
    order_ok = bool(np.all(S >= 0) and np.all(S[:-1] >= S[1:]))
    st.success("✅ A = U S Vᵀ matches: multiplying the factors rebuilds A") if ok_svd else st.error("❌ A = U S Vᵀ does not match")
    st.success("✅ UᵀU = I and VᵀV = I: U and Vᵀ are orthogonal matrices") if (u_ok and vt_ok) else st.error("❌ Orthogonality check did not match")
    st.success("✅ Singular values satisfy σ₁ ≥ σ₂ ≥ σ₃ ≥ 0 (non-negative and sorted)") if order_ok else st.error("❌ Singular value ordering check failed")


# Show Module 10 formulas, need for SVD, and mapping to svd_utils.py functions
def show_syllabus_tab(m, n, k):
    st.latex(r"A = U S V^T \qquad A_k = \sum_{i=1}^{k} \sigma_i u_i v_i^T")
    st.write(
        "**Why SVD is needed:** SVD works on **any** rectangular `m × n` matrix (like a photo), "
        "splitting it into three simpler matrices `U`, `S`, and `Vᵀ`.\n\n"
        "**Key properties:** `U` and `Vᵀ` are orthogonal (`UᵀU = I`, `VᵀV = I`), and the singular values "
        "in `S` are non-negative and sorted from largest to smallest.\n\n"
        "**Image compression:** Keeping only the top `k` singular values reduces dimensionality and shrinks "
        "the numbers stored while preserving the main image."
    )
    st.info(f"For your {m}×{n} image at k = {k}: original stores 3×({m}×{n}) = {3*m*n:,} numbers; SVD stores 3×{k}×({m}+{n}+1) = {3*k*(m+n+1):,} numbers.")
    st.write("### How Code Maps to Module 10 (`svd_utils.py`)")
    st.dataframe(SYLLABUS_ROWS, hide_index=True, row_height=36, width="stretch")


# Top hero banner introducing the course and project
st.markdown(
    '<div class="hero">'
    '<span class="pill">Linear Algebra Essentials</span>'
    '<span class="pill">Module 10 • SVD</span>'
    '<span class="pill">Image Compression</span>'
    '<h1>📐 SVD Image Compressor</h1>'
    '<p>An interactive mathematics lab demonstrating Singular Value Decomposition, dimensionality reduction, and image compression with NumPy.</p>'
    '</div>',
    unsafe_allow_html=True,
)

# Sidebar defaults to a built-in sample image so the app works immediately
with st.sidebar:
    st.header("Controls")
    source = st.radio("Choose image source", ["Geometric Shapes", "Color Gradient (Low Rank)", "Checkerboard (Rank 2)", "Upload my own"])
    uploaded_file = None
    if source == "Upload my own":
        uploaded_file = st.file_uploader("Upload JPG or PNG", type=["jpg", "jpeg", "png"])
        st.caption("Grayscale or transparent images are converted to RGB and resized to 500 px.")

# Load the selected built-in image, or fall back to Geometric Shapes if no upload yet
if source == "Upload my own" and uploaded_file is not None:
    img = load_image(uploaded_file)
elif source == "Upload my own":
    st.info("Upload a JPG or PNG from the sidebar to compress your own photo. Showing the built-in sample below.")
    img = make_sample_image("Geometric Shapes")
else:
    img = make_sample_image(source)

# Step 1: split image into R, G, B matrices and compute SVD once per channel
R, G, B = split_channels(img)
m, n = R.shape
max_k = min(m, n)
U_r, S_r, Vt_r = compute_svd(R)
U_g, S_g, Vt_g = compute_svd(G)
U_b, S_b, Vt_b = compute_svd(B)

# Step 2: keep energy target buttons and k slider synced in the sidebar
with st.sidebar:
    if "k_slider" not in st.session_state:
        st.session_state["k_slider"] = min(20, max_k)
    show_energy_buttons(S_r, max_k)
    st.session_state["k_slider"] = max(1, min(int(st.session_state["k_slider"]), max_k))
    k = st.slider("Singular values kept (k)", 1, max_k, key="k_slider")
    st.caption(f"Matrix size: **{m} × {n}** (max rank = {max_k})")
    use_log = st.checkbox("Log scale on singular values", value=True)

# Step 3: compress image and compute PSNR, energy retained, and storage saved
compressed = compress_image(R, G, B, k)
psnr = calculate_psnr(img, compressed)
energy = energy_retained(S_r, k)
saved = storage_saved(m, n, k)

# Step 4: show live factorization sizes and 4 key metrics (energy next to PSNR)
show_equation_shapes(m, n, k)
m1, m2, m3, m4 = st.columns(4)
m1.metric("PSNR (Quality)", "∞ dB" if psnr == float("inf") else f"{psnr:.2f} dB", quality_label(psnr))
m2.metric("Energy Retained", f"{energy:.2f}%", f"rank {k} of {max_k}")
m3.metric("Values Stored", f"{3*k*(m+n+1):,}", f"of {3*m*n:,}")
m4.metric("Storage Saved", f"{saved:.1f}%", "smaller" if saved >= 0 else "larger")

# Step 5: organize visual results, progression row, graphs, and guide in tabs
tab_visual, tab_graphs, tab_guide = st.tabs(["Visual Comparison", "Math Graphs", "Formula & Syllabus Guide"])

with tab_visual:
    v1, v2, v3 = st.columns(3)
    with v1:
        st.image(img, caption=f"Original ({m}×{n})", width="stretch")
    with v2:
        st.image(compressed, caption=f"Compressed (k = {k})", width="stretch")
    with v3:
        fig_h = plot_diff_heatmap(img, compressed)
        st.pyplot(fig_h)
        plt.close(fig_h)
    st.download_button(f"Download Compressed PNG (k = {k})", image_to_png_bytes(compressed), f"compressed_k{k}.png", "image/png")
    show_k_strip(R, G, B, S_r, max_k)

with tab_graphs:
    g1, g2 = st.columns(2)
    with g1:
        f1 = plot_singular_values(S_r, S_g, S_b, k, use_log)
        st.pyplot(f1)
        plt.close(f1)
        f3 = plot_error_vs_k(R, U_r, S_r, Vt_r, max_k, k)
        st.pyplot(f3)
        plt.close(f3)
    with g2:
        f2 = plot_energy_curve(S_r, k)
        st.pyplot(f2)
        plt.close(f2)
        f4 = plot_storage_bars(m, n, k)
        st.pyplot(f4)
        plt.close(f4)

with tab_guide:
    show_syllabus_tab(m, n, k)

# Step 6: plain-English explanation box directly below the main results
show_explanation_box(k, max_k, saved, energy, psnr)

# Step 7: collapsed 3x3 Matrix Lab placed below the main compressor results
with st.expander("3×3 Matrix Lab (Prove A = U S Vᵀ & SVD Properties)", expanded=False):
    show_matrix_lab()
