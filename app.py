import glob
import html
import os
import tempfile
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

# -----------------------------------------------------------------------------
# Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AgriPest AI | Agricultural Pest Identification",
    page_icon="🪲",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1280px;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(19, 28, 38, 0.92));
        border: 1px solid rgba(16, 185, 129, 0.28);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.15rem;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(16, 185, 129, 0.16);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        margin-bottom: 0.45rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.3rem 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #CBD5E1;
        margin: 0;
    }
    .pred-card {
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
    }
    .pred-card-high {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .pred-card-low {
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.4);
    }
    .pred-status {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
    }
    .pred-species {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.45rem 0;
    }
    .pred-meta {
        font-size: 0.88rem;
        color: #CBD5E1;
    }
    .prob-row {
        margin-bottom: 0.65rem;
    }
    .prob-label-row {
        display: flex;
        justify-content: space-between;
        font-size: 0.88rem;
        margin-bottom: 0.24rem;
        color: #E2E8F0;
    }
    .prob-track {
        width: 100%;
        height: 8px;
        background: rgba(148, 163, 184, 0.16);
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #059669, #34D399);
    }
    .prob-fill-muted {
        height: 100%;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.55);
    }
    .sidebar-brand {
        font-size: 1.25rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.15rem;
    }
    .sidebar-tagline {
        font-size: 0.84rem;
        color: #94A3B8;
        margin-bottom: 1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Default IP102 Classes (Fallback if classes.txt is not found locally)
# -----------------------------------------------------------------------------
DEFAULT_IP102_CLASSES = [
    "rice leaf roller", "rice leaf caterpillar", "paddy stem maggot", "asiatic rice borer",
    "yellow rice borer", "rice gall midge", "Rice Stemfly", "brown plant hopper",
    "white backed plant hopper", "small brown plant hopper", "rice water weevil", "rice leafhopper",
    "grain spreader thrips", "rice shell pest", "grub", "mole cricket",
    "wireworm", "white margined moth", "black cutworm", "large cutworm",
    "yellow cutworm", "red spider", "corn borer", "army worm",
    "aphids", "Potosiabre vitarsis", "peach borer", "english grain aphid",
    "green bug", "bird cherry-oataphid", "wheat blossom midge", "penthaleus major",
    "longlegged spider mite", "wheat phloeothrips", "wheat sawfly", "cerodonta denticornis",
    "beet fly", "flea beetle", "cabbage army worm", "beet army worm",
    "Beet spot flies", "meadow moth", "beet weevil", "sericaorient alismots chulsky",
    "alfalfa weevil", "flax budworm", "alfalfa plant bug", "tarnished plant bug",
    "Locustoidea", "lytta polita", "legume blister beetle", "blister beetle",
    "therioaphis maculata Buckton", "odontothrips loti", "Thrips", "alfalfa seed chalcid",
    "Pieris canidia", "Apolygus lucorum", "Limacodidae", "Viteus vitifoliae",
    "Colomerus vitis", "Brevipoalpus lewisi McGregor", "oides decempunctata", "Polyphagotars onemus latus",
    "Pseudococcus comstocki Kuwana", "parathrene regalis", "Ampelophaga", "Lycorma delicatula",
    "Xylotrechus", "Cicadella viridis", "Miridae", "Trialeurodes vaporariorum",
    "Erythroneura apicalis", "Papilio xuthus", "Panonchus citri McGregor", "Phyllocoptes oleiverus ashmead",
    "Icerya purchasi Maskell", "Unaspis yanonensis", "Ceroplastes rubens", "Chrysomphalus aonidum",
    "Parlatoria zizyphus Lucus", "Nipaecoccus vastalor", "Aleurocanthus spiniferus", "Tetradacus c Bactrocera minax",
    "Dacus dorsalis(Hendel)", "Bactrocera tsuneonis", "Prodenia litura", "Adristyrannus",
    "Phyllocnistis citrella Stainton", "Toxoptera citricidus", "Toxoptera aurantii", "Aphis citricola Vander Goot",
    "Scirtothrips dorsalis Hood", "Dasineura sp", "Lawana imitata Melichar", "Salurnis marginella Guerr",
    "Deporaus marginatus Pascoe", "Chlumetia transversa", "Mango flat beak leafhopper", "Rhytidodera bowrinii white",
    "Sternochetus frigidus", "Cicadellidae",
]

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FRIENDLY_MODEL_LABELS = {
    "resnet50_best.pth": "ResNet50 (Best Accuracy)",
    "mobilenetv3_best.pth": "MobileNetV3-Large (Fast & Lightweight)",
}


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def load_class_names(classes_txt_path: str) -> list[str]:
    """Parses IP102 classes.txt (stripping leading numeric IDs) or uses fallback."""
    if os.path.exists(classes_txt_path):
        names = []
        with open(classes_txt_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2 and parts[0].isdigit():
                    names.append(parts[1].strip())
                elif line.strip():
                    names.append(line.strip())
        if names:
            return names
    return DEFAULT_IP102_CLASSES


def find_available_models(base_dir: str) -> list[str]:
    """Searches for trained PyTorch (.pth) and YOLO (.pt) weights in the project directory."""
    if not base_dir or not os.path.isdir(base_dir):
        return []

    patterns = [
        os.path.join(base_dir, "models", "**", "*.pth"),
        os.path.join(base_dir, "models", "**", "*.pt"),
        os.path.join(base_dir, "**", "weights", "*.pth"),
        os.path.join(base_dir, "**", "weights", "*.pt"),
        os.path.join(base_dir, "*.pth"),
        os.path.join(base_dir, "*.pt"),
    ]
    found = []
    for pattern in patterns:
        found.extend(glob.glob(pattern, recursive=True))

    # Prefer ResNet50 first as the default highest-accuracy model.
    def sort_key(path: str) -> tuple[int, str]:
        name = os.path.basename(path).lower()
        priority = 0 if "resnet50" in name else (1 if "mobilenet" in name else 2)
        return (priority, name)

    return sorted({os.path.normpath(p) for p in found}, key=sort_key)


def format_model_label(model_path: str) -> str:
    """Formats a model path into a clean user-facing label."""
    filename = os.path.basename(model_path)
    return FRIENDLY_MODEL_LABELS.get(filename, filename)


def _extract_state_dict(checkpoint) -> dict:
    """Extracts a PyTorch state_dict from a raw or wrapped checkpoint."""
    if isinstance(checkpoint, nn.Module):
        return checkpoint.state_dict()
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
        return {
            k.removeprefix("module."): v
            for k, v in checkpoint.items()
            if isinstance(v, torch.Tensor)
        }
    raise ValueError("Unsupported checkpoint format; expected a state_dict or nn.Module.")


@st.cache_resource
def load_torch_classifier(weights_path: str, mtime: float):
    """Loads and caches a trained ResNet50 or MobileNetV3-Large PyTorch classifier."""
    _ = mtime
    checkpoint = torch.load(weights_path, map_location=DEVICE, weights_only=False)
    state_dict = _extract_state_dict(checkpoint)

    if "fc.weight" in state_dict and "layer4.0.conv1.weight" in state_dict:
        num_classes = state_dict["fc.weight"].shape[0]
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        arch_name = "ResNet50"
    elif "classifier.3.weight" in state_dict and "features.0.0.weight" in state_dict:
        num_classes = state_dict["classifier.3.weight"].shape[0]
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        arch_name = "MobileNetV3-Large"
    else:
        raise ValueError(
            "Unrecognized PyTorch checkpoint architecture. "
            "Expected a ResNet50 or MobileNetV3-Large state_dict."
        )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model, arch_name


@st.cache_resource
def load_yolo_model(weights_path: str, mtime: float):
    """Lazily imports ultralytics and loads a YOLO .pt model."""
    _ = mtime
    from ultralytics import YOLO

    return YOLO(weights_path)


def generate_gradcam(model: nn.Module, arch_name: str, input_tensor: torch.Tensor, target_class: int) -> np.ndarray:
    """Computes a normalized 224x224 Grad-CAM heatmap for ResNet50 or MobileNetV3-Large."""
    target_layer = model.layer4[-1] if arch_name == "ResNet50" else model.features[-1]
    activations = []
    gradients = []

    def forward_hook(_module, _inputs, output):
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    hook = target_layer.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            output = model(input_tensor)
            score = output[0, target_class]
            score.backward()

        activation = activations[0]
        gradient = gradients[0]
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * activation, dim=1)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().detach().cpu().numpy()
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        return cam_np
    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)


def overlay_gradcam(image: Image.Image, cam_map: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlays a Grad-CAM heatmap onto a 224x224 RGB copy of the input image."""
    resized_rgb = np.array(image.resize((224, 224)))
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_map), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * resized_rgb.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def get_class_label(idx: int, class_names: list[str], fallback_names: Optional[dict] = None) -> str:
    """Resolves a human-readable pest name for a class index."""
    if 0 <= idx < len(class_names):
        return class_names[idx]
    if fallback_names and idx in fallback_names:
        return fallback_names[idx]
    return f"Class {idx}"


def render_classification_results(
    sorted_indices: np.ndarray,
    sorted_confs: np.ndarray,
    class_names: list[str],
    conf_threshold: float,
    top_k: int,
    model_label: str,
    fallback_names: Optional[dict] = None,
) -> int:
    """Renders the hero prediction card, clean probability bars, and expandable data table."""
    best_idx = int(sorted_indices[0])
    best_conf = float(sorted_confs[0])
    best_label = get_class_label(best_idx, class_names, fallback_names)
    is_confident = best_conf >= conf_threshold

    card_cls = "pred-card-high" if is_confident else "pred-card-low"
    status_color = "#34D399" if is_confident else "#FBBF24"
    status_text = "Confident Match" if is_confident else f"Low Confidence (Below {conf_threshold * 100:.0f}%)"

    st.markdown(
        f"""
        <div class="pred-card {card_cls}">
            <div class="pred-status" style="color: {status_color};">{html.escape(status_text)}</div>
            <div class="pred-species">{html.escape(best_label.title())}</div>
            <div class="pred-meta">
                Confidence: <strong>{best_conf * 100:.2f}%</strong> &nbsp;•&nbsp;
                Class ID: <strong>#{best_idx}</strong> &nbsp;•&nbsp;
                Model: <strong>{html.escape(model_label)}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(f"**Top-{top_k} Candidate Species**")
    records = []
    bars_html = []
    for rank, (idx, score) in enumerate(zip(sorted_indices, sorted_confs)):
        idx = int(idx)
        pct = float(score) * 100.0
        label = get_class_label(idx, class_names, fallback_names)
        records.append(
            {
                "Rank": rank + 1,
                "Class ID": idx,
                "Pest Species": label.title(),
                "Confidence (%)": round(pct, 2),
            }
        )
        fill_cls = "prob-fill" if rank == 0 else "prob-fill-muted"
        bar_width = min(max(pct, 1.5), 100.0)
        bars_html.append(
            f"""
            <div class="prob-row">
                <div class="prob-label-row">
                    <span>{rank + 1}. {html.escape(label.title())}</span>
                    <span><strong>{pct:.2f}%</strong></span>
                </div>
                <div class="prob-track">
                    <div class="{fill_cls}" style="width: {bar_width:.2f}%;"></div>
                </div>
            </div>
            """
        )

    st.markdown("".join(bars_html), unsafe_allow_html=True)

    with st.expander("View detailed prediction table"):
        df_preds = pd.DataFrame(records)
        st.dataframe(df_preds, width="stretch", hide_index=True)

    return best_idx


def render_benchmarks_tab(project_dir: str) -> None:
    """Displays verified benchmark metrics and saved evaluation plots from results/."""
    results_dir = os.path.join(project_dir, "results")
    comp_csv = os.path.join(results_dir, "model_comparison.csv")
    eff_csv = os.path.join(results_dir, "model_efficiency_comparison.csv")

    if not os.path.exists(comp_csv) or not os.path.exists(eff_csv):
        st.info("Benchmark CSV files were not found in the `results/` folder.")
        return

    df_comp = pd.read_csv(comp_csv)
    df_eff = pd.read_csv(eff_csv)

    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        with st.container(border=True):
            st.markdown("#### ResNet50")
            st.caption("Higher accuracy • Best overall F1-score")
            m1, m2, m3 = st.columns(3)
            m1.metric("Test Accuracy", "63.57%")
            m2.metric("Weighted F1", "0.6465")
            m3.metric("Model Size", "90.8 MB")

    with col_b:
        with st.container(border=True):
            st.markdown("#### MobileNetV3-Large")
            st.caption("5.4× smaller • Faster inference throughput")
            m1, m2, m3 = st.columns(3)
            m1.metric("Test Accuracy", "61.72%")
            m2.metric("Weighted F1", "0.6230")
            m3.metric("Model Size", "16.7 MB")

    t1, t2 = st.columns(2, gap="medium")
    with t1:
        st.markdown("##### Classification Metrics")
        st.dataframe(df_comp, width="stretch", hide_index=True)
    with t2:
        st.markdown("##### Efficiency Metrics")
        df_eff_display = df_eff.copy()
        for col in ("Model Size (MB)", "Inference Time (ms/image)", "Images per Second"):
            if col in df_eff_display.columns:
                df_eff_display[col] = df_eff_display[col].round(2)
        st.dataframe(df_eff_display, width="stretch", hide_index=True)

    available_plots = {
        "Test Accuracy Comparison": "test_accuracy_comparison.png",
        "Inference Speed Comparison": "inference_time_comparison.png",
        "Model Size Comparison": "model_size_comparison.png",
        "Throughput Comparison": "throughput_comparison.png",
        "Grad-CAM Comparison": "gradcam_comparison.png",
        "ResNet50 Accuracy Curve": "resnet50_accuracy.png",
        "MobileNetV3 Accuracy Curve": "mobilenetv3_accuracy.png",
    }
    existing_plots = {
        title: os.path.join(results_dir, fname)
        for title, fname in available_plots.items()
        if os.path.exists(os.path.join(results_dir, fname))
    }
    if existing_plots:
        st.markdown("##### Saved Evaluation Charts")
        selected_plot = st.selectbox("Choose a chart to inspect", list(existing_plots.keys()))
        st.image(existing_plots[selected_plot], width="stretch")


def render_catalog_tab(class_names: list[str]) -> None:
    """Provides a searchable directory of all supported IP102 pest species."""
    search_query = st.text_input(
        "Search pest species",
        placeholder="Type a name (e.g., rice, beetle, aphid, moth)...",
    ).strip().lower()

    rows = [
        {"Class ID": i, "Pest Species": name.title()}
        for i, name in enumerate(class_names)
        if not search_query or search_query in name.lower()
    ]
    st.caption(f"Showing **{len(rows)}** of **{len(class_names)}** supported pest categories.")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=440)


# -----------------------------------------------------------------------------
# Sidebar: Clean & User-Friendly Controls
# -----------------------------------------------------------------------------
app_dir = os.path.dirname(os.path.abspath(__file__))
default_project_dir = "/content/AgriPest_AI" if os.path.exists("/content/AgriPest_AI") else app_dir

with st.sidebar:
    st.markdown('<div class="sidebar-brand">🪲 AgriPest AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-tagline">Smart Crop Pest Diagnosis</div>', unsafe_allow_html=True)

    project_dir = st.session_state.get("project_dir_input", default_project_dir)
    available_models = find_available_models(project_dir)

    model_path = None
    if available_models:
        model_path = st.selectbox(
            "AI Model",
            available_models,
            format_func=format_model_label,
            help="ResNet50 gives the highest accuracy; MobileNetV3-Large is faster and lighter.",
        )
    else:
        st.warning("No trained models found in `models/`. Upload weights below.")

    show_gradcam = st.toggle(
        "Show Grad-CAM Heatmap",
        value=True,
        help="Highlights image regions that influenced the AI model's decision.",
    )
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        help="Predictions below this score are flagged as low-confidence.",
    )
    top_k = st.slider("Top-K Predictions", min_value=3, max_value=10, value=5)

    with st.expander("⚙️ Advanced Options", expanded=False):
        project_dir = st.text_input(
            "Project Directory",
            value=default_project_dir,
            key="project_dir_input",
        )
        uploaded_weights = st.file_uploader(
            "Upload Custom Weights (.pth / .pt)",
            type=["pth", "pt"],
        )
        if uploaded_weights is not None:
            temp_weights_path = os.path.join(tempfile.gettempdir(), uploaded_weights.name)
            with open(temp_weights_path, "wb") as f:
                f.write(uploaded_weights.getbuffer())
            model_path = temp_weights_path
            st.success(f"Using `{uploaded_weights.name}`")

        st.caption(f"Compute device: **{DEVICE.type.upper()}**")

classes_path = os.path.join(project_dir, "dataset", "processed", "classes.txt")
class_names = load_class_names(classes_path)

# -----------------------------------------------------------------------------
# Hero Header
# -----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-badge">IP102 Deep Learning Classifier • {len(class_names)} Pest Species</div>
        <div class="hero-title">🪲 AgriPest AI — Agricultural Pest Identification</div>
        <p class="hero-subtitle">
            Upload a field specimen photo or capture one live to get instant pest identification,
            confidence breakdown, and visual Grad-CAM attention heatmaps.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Main Navigation Tabs
# -----------------------------------------------------------------------------
tab_identify, tab_benchmarks, tab_catalog = st.tabs(
    ["🔍 Identify Pest", "📊 Model Benchmarks", f"📖 Pest Catalog ({len(class_names)})"]
)

with tab_identify:
    tab_upload, tab_camera = st.tabs(["📁 Upload Image", "📷 Live Camera"])

    input_image = None
    image_source_label = ""

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Choose a pest image (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded_file is not None:
            input_image = Image.open(uploaded_file).convert("RGB")
            image_source_label = uploaded_file.name

    with tab_camera:
        camera_photo = st.camera_input("Capture a live photo of the specimen")
        if camera_photo is not None:
            input_image = Image.open(camera_photo).convert("RGB")
            image_source_label = "Live Camera Capture"

    if input_image is not None:
        col_img, col_res = st.columns([1.05, 1.15], gap="large")

        with col_img:
            with st.container(border=True):
                st.markdown("#### Specimen & Attention View")
                img_w, img_h = input_image.size
                st.caption(f"Source: `{image_source_label}` • Resolution: {img_w}×{img_h}")
                img_slot = st.empty()

        with col_res:
            with st.container(border=True):
                st.markdown("#### Diagnosis & Confidence")

                if model_path is None or not os.path.exists(model_path):
                    st.error(
                        "Model weights not loaded. Select a model in the sidebar or upload a `.pth`/`.pt` file."
                    )
                    with img_slot.container():
                        st.image(input_image, caption="Original Specimen", width="stretch")
                elif model_path.lower().endswith(".pth"):
                    try:
                        with st.spinner("Analyzing specimen..."):
                            model, arch_name = load_torch_classifier(model_path, os.path.getmtime(model_path))
                            input_tensor = IMAGE_TRANSFORM(input_image).unsqueeze(0).to(DEVICE)
                            with torch.no_grad():
                                logits = model(input_tensor)
                                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

                        sorted_indices = np.argsort(probs)[::-1][:top_k]
                        sorted_confs = probs[sorted_indices]

                        best_idx = render_classification_results(
                            sorted_indices=sorted_indices,
                            sorted_confs=sorted_confs,
                            class_names=class_names,
                            conf_threshold=conf_threshold,
                            top_k=top_k,
                            model_label=arch_name,
                        )

                        with img_slot.container():
                            if show_gradcam:
                                cam_map = generate_gradcam(model, arch_name, input_tensor, best_idx)
                                cam_overlay = overlay_gradcam(input_image, cam_map)
                                p1, p2 = st.columns(2, gap="small")
                                p1.image(input_image, caption="Original Image", width="stretch")
                                p2.image(cam_overlay, caption=f"{arch_name} Grad-CAM", width="stretch")
                            else:
                                st.image(input_image, caption="Original Image", width="stretch")
                    except Exception as exc:
                        st.error(f"Failed to run PyTorch model inference: {exc}")
                        with img_slot.container():
                            st.image(input_image, caption="Original Image", width="stretch")
                else:
                    try:
                        with st.spinner("Running YOLO inference..."):
                            yolo_model = load_yolo_model(model_path, os.path.getmtime(model_path))
                            results = yolo_model.predict(source=input_image, conf=conf_threshold, verbose=False)
                            result = results[0]

                        if getattr(result, "probs", None) is not None:
                            all_probs = result.probs.data.cpu().numpy()
                            sorted_indices = np.argsort(all_probs)[::-1][:top_k]
                            sorted_confs = all_probs[sorted_indices]
                            render_classification_results(
                                sorted_indices=sorted_indices,
                                sorted_confs=sorted_confs,
                                class_names=class_names,
                                conf_threshold=conf_threshold,
                                top_k=top_k,
                                model_label="YOLO Classifier",
                                fallback_names=result.names,
                            )
                            with img_slot.container():
                                st.image(input_image, caption="Original Image", width="stretch")
                        elif getattr(result, "boxes", None) is not None and len(result.boxes) > 0:
                            annotated_bgr = result.plot()
                            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                            with img_slot.container():
                                p1, p2 = st.columns(2, gap="small")
                                p1.image(input_image, caption="Original Image", width="stretch")
                                p2.image(annotated_rgb, caption="Detected Boxes", width="stretch")

                            det_records = []
                            for box in result.boxes:
                                cls_id = int(box.cls[0].item())
                                conf = float(box.conf[0].item())
                                det_records.append(
                                    {
                                        "Class ID": cls_id,
                                        "Detected Pest": get_class_label(cls_id, class_names, result.names).title(),
                                        "Confidence (%)": round(conf * 100, 2),
                                    }
                                )
                            df_dets = pd.DataFrame(det_records).sort_values(by="Confidence (%)", ascending=False)
                            top_det = df_dets.iloc[0]
                            st.success(f"### Top Detection: **{top_det['Detected Pest']}**")
                            st.metric("Highest Confidence Score", f"{top_det['Confidence (%)']:.2f}%")
                            st.dataframe(df_dets, width="stretch", hide_index=True)
                        else:
                            st.warning("No pest detected above the selected confidence threshold.")
                            with img_slot.container():
                                st.image(input_image, caption="Original Image", width="stretch")
                    except Exception as exc:
                        st.error(f"Failed to run YOLO model inference: {exc}")
                        with img_slot.container():
                            st.image(input_image, caption="Original Image", width="stretch")
    else:
        st.info("👆 Upload a field image or switch to **Live Camera** above to classify a crop pest.")

with tab_benchmarks:
    render_benchmarks_tab(project_dir)

with tab_catalog:
    render_catalog_tab(class_names)
