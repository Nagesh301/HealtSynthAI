import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.preprocess import load_and_preprocess
from src.train import train_ctgan
from src.generate import generate
from src.evaluate import compare_distributions, privacy_checks
from src.utils import postprocess_synthetic
from scripts.generate_sample_real import generate_sample_data

# Import sample image generator (doesn't require PyTorch)
try:
    from scripts.generate_sample_images import generate_sample_images
except ImportError:
    generate_sample_images = None

# Optional image GAN imports (require PyTorch)
try:
    import torch  # noqa: F401
    from src.image_gan import TrainConfig, train_gan, generate_images as gan_generate_images
    IMAGE_GAN_AVAILABLE = True
except (ImportError, AttributeError, ModuleNotFoundError):
    IMAGE_GAN_AVAILABLE = False
    TrainConfig = None
    train_gan = None
    gan_generate_images = None

st.set_page_config(
    page_title="Synthetic Healthcare Data Generator",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 AI-Generated Synthetic Healthcare Data")
st.markdown("### Privacy-Preserving Healthcare Data Synthesis using CTGAN")

if 'trained_model' not in st.session_state:
    st.session_state.trained_model = None
if 'synthetic_data' not in st.session_state:
    st.session_state.synthetic_data = None
if 'real_data' not in st.session_state:
    st.session_state.real_data = None
if 'image_model_path' not in st.session_state:
    st.session_state.image_model_path = None

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Data",
    "🎓 Train Model",
    "🔄 Generate Synthetic",
    "📈 Evaluation",
    "🖼️ Image Studio"
])

with tab1:
    st.header("Healthcare Dataset")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Generate Sample Data")
        n_samples = st.slider("Number of samples", 50, 200, 100, 10)
        
        if st.button("Generate Sample Dataset", type="primary"):
            with st.spinner("Generating sample data..."):
                df = generate_sample_data(n=n_samples, output_path='data/real.csv')
                st.session_state.real_data = df
                st.success(f"Generated {n_samples} sample records!")
    
    with col2:
        st.subheader("Or Upload Your Data")
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            df.to_csv('data/real.csv', index=False)
            st.session_state.real_data = df
            st.success("File uploaded successfully!")
    
    if os.path.exists('data/real.csv'):
        if st.session_state.real_data is None:
            st.session_state.real_data = pd.read_csv('data/real.csv')
        
        st.subheader("Dataset Preview")
        st.dataframe(st.session_state.real_data.head(10), use_container_width=True)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Records", len(st.session_state.real_data))
        with col2:
            st.metric("Features", len(st.session_state.real_data.columns))
        with col3:
            st.metric("Missing Values", st.session_state.real_data.isnull().sum().sum())
        
        st.subheader("Dataset Statistics")
        st.dataframe(st.session_state.real_data.describe(), use_container_width=True)

with tab2:
    st.header("Train CTGAN Model")
    
    if not os.path.exists('data/real.csv'):
        st.warning("Please generate or upload data in the Data tab first!")
    else:
        st.info("💡 CTGAN (Conditional Tabular GAN) learns the patterns in your data to generate realistic synthetic records.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            epochs = st.number_input("Training Epochs", min_value=10, max_value=1000, value=100, step=10,
                                    help="More epochs = better quality but longer training time")
        
        with col2:
            st.metric("Recommended for Demo", "50-100 epochs")
        
        if st.button("Start Training", type="primary"):
            with st.spinner(f"Training CTGAN model with {epochs} epochs... This may take a few minutes."):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                status_text.text("Preprocessing data...")
                progress_bar.progress(20)
                
                df = load_and_preprocess('data/real.csv')
                df.to_csv('data/real_processed.csv', index=False)
                
                status_text.text("Training CTGAN model...")
                progress_bar.progress(40)
                
                try:
                    model = train_ctgan(df, 'models/ctgan.pkl', epochs=epochs)
                    st.session_state.trained_model = model
                    
                    progress_bar.progress(100)
                    status_text.text("Training complete!")
                    
                    st.success(f"✅ Model trained successfully with {epochs} epochs!")
                    st.balloons()
                except Exception as e:
                    st.error(f"Training failed: {str(e)}")
        
        if os.path.exists('models/ctgan.pkl'):
            st.success("✓ Trained model available")
            if st.button("Load Existing Model"):
                import joblib
                st.session_state.trained_model = joblib.load('models/ctgan.pkl')
                st.success("Model loaded!")

with tab3:
    st.header("Generate Synthetic Data")
    
    if not os.path.exists('models/ctgan.pkl'):
        st.warning("Please train a model in the Train Model tab first!")
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            n_synthetic = st.number_input("Number of synthetic records", min_value=10, max_value=1000, value=100, step=10)
        
        if st.button("Generate Synthetic Data", type="primary"):
            with st.spinner(f"Generating {n_synthetic} synthetic records..."):
                try:
                    synth_df = generate('models/ctgan.pkl', n_synthetic, 'data/synthetic.csv')
                    st.session_state.synthetic_data = synth_df
                    st.success(f"✅ Generated {n_synthetic} synthetic records!")
                except Exception as e:
                    st.error(f"Generation failed: {str(e)}")
        
        if os.path.exists('data/synthetic.csv'):
            if st.session_state.synthetic_data is None:
                st.session_state.synthetic_data = pd.read_csv('data/synthetic.csv')
            
            st.subheader("Synthetic Data Preview")
            st.dataframe(st.session_state.synthetic_data.head(10), use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Synthetic Records", len(st.session_state.synthetic_data))
            with col2:
                csv = st.session_state.synthetic_data.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download CSV",
                    data=csv,
                    file_name="synthetic_healthcare_data.csv",
                    mime="text/csv"
                )

with tab4:
    st.header("Evaluation & Privacy Analysis")
    
    if not os.path.exists('data/synthetic.csv') or not os.path.exists('data/real_processed.csv'):
        st.warning("Please generate synthetic data first!")
    else:
        if st.button("Run Evaluation", type="primary"):
            with st.spinner("Evaluating synthetic data quality and privacy..."):
                real_df = pd.read_csv('data/real_processed.csv')
                synth_df = pd.read_csv('data/synthetic.csv')
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                status_text.text("Comparing distributions...")
                progress_bar.progress(30)
                dist_results = compare_distributions(real_df, synth_df, 'reports')
                
                status_text.text("Running privacy checks...")
                progress_bar.progress(60)
                privacy_results = privacy_checks(real_df, synth_df, 'reports')
                
                progress_bar.progress(100)
                status_text.text("Evaluation complete!")
                
                st.success("✅ Evaluation complete!")
        
        if os.path.exists('reports/ks_results.json'):
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📊 Statistical Similarity")
                
                import json
                with open('reports/ks_results.json', 'r') as f:
                    ks_results = json.load(f)
                
                for col, result in ks_results.items():
                    status = "✅" if result['similar'] else "⚠️"
                    st.write(f"{status} **{col}**: p-value = {result['p_value']:.4f}")
            
            with col2:
                st.subheader("🔒 Privacy Metrics")
                
                if os.path.exists('reports/privacy_results.json'):
                    with open('reports/privacy_results.json', 'r') as f:
                        privacy_results = json.load(f)
                    
                    st.metric("Exact Matches", f"{privacy_results['exact_matches']} ({privacy_results['exact_match_percentage']:.2f}%)")
                    
                    if privacy_results.get('membership_inference_auc'):
                        st.metric("Membership Inference AUC", f"{privacy_results['membership_inference_auc']:.4f}")
                        st.write(f"**Privacy Risk**: {privacy_results['privacy_risk']}")
        
        if os.path.exists('reports/plots'):
            st.subheader("📈 Distribution Visualizations")
            
            plot_files = sorted([f for f in os.listdir('reports/plots') if f.endswith('.png')])
            
            if plot_files:
                cols_per_row = 2
                for i in range(0, len(plot_files), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, col in enumerate(cols):
                        if i + j < len(plot_files):
                            with col:
                                st.image(f'reports/plots/{plot_files[i+j]}', use_container_width=True)

with tab5:
    st.header("Medical Image Studio (DCGAN)")
    st.markdown("Generate synthetic medical-style images (e.g., X-rays) using a lightweight DCGAN. "
                "Install the optional extras with `pip install -e .[image]` for PyTorch support.")

    # Check PyTorch availability
    try:
        import torch  # noqa: F401
        torch_available = True
    except ImportError:
        torch_available = False

    if not IMAGE_GAN_AVAILABLE:
        st.warning("⚠️ **GAN Training/Generation requires PyTorch.** Install with: `pip install -e .[image]`")
        st.info("💡 **You can still:** Generate sample images, upload images, and view your dataset. "
                "GAN training and generation will be available after installing PyTorch.")

    image_real_dir = Path("data/images/real")
    image_real_dir.mkdir(parents=True, exist_ok=True)
    image_synth_dir = Path("data/images/synthetic")
    image_model_dir = Path("models/image_gan")
    default_model_path = image_model_dir / "image_gan.pt"

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Sample Dataset")
        img_count = st.slider("Number of toy images", 50, 500, 200, 50, key="img_sample_slider")
        img_size = st.selectbox("Image size (px)", [32, 48, 64, 96], index=2)

        if st.button("Generate Sample Images", type="primary", key="btn_sample_imgs"):
            with st.spinner(f"Creating {img_count} toy images..."):
                if generate_sample_images:
                    generate_sample_images(n=img_count, image_size=img_size, output_dir=str(image_real_dir))
                    st.success(f"Created {img_count} images in `{image_real_dir}`")
                else:
                    st.error("Image generation not available")

        with col2:
            st.subheader("Upload Your Images")
            uploaded_imgs = st.file_uploader(
                "Upload PNG/JPG files", type=["png", "jpg", "jpeg"], accept_multiple_files=True, key="img_uploader"
            )
            if uploaded_imgs:
                saved = 0
                for img in uploaded_imgs:
                    dest = image_real_dir / img.name
                    with open(dest, "wb") as f:
                        f.write(img.getbuffer())
                    saved += 1
                st.success(f"Saved {saved} image(s) to `{image_real_dir}`")

        real_images = sorted([
            p for p in image_real_dir.glob("**/*")
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        ])

        if real_images:
            st.subheader("Real Dataset Preview")
            st.write(f"{len(real_images)} image(s) available for training.")
            preview_cols = st.columns(6)
            for idx, path in enumerate(real_images[:6]):
                with preview_cols[idx]:
                    st.image(str(path), caption=path.name, use_column_width=True)
        else:
            st.info("No images found yet. Generate samples or upload your own.")

        st.divider()
        st.subheader("Train Image GAN")

        if not torch_available:
            st.warning("PyTorch not detected. Run `pip install -e .[image]` to enable GAN training.")
        elif len(real_images) < 32:
            st.warning("Add at least 32 images to `data/images/real` before training.")
        else:
            col_train1, col_train2, col_train3 = st.columns(3)
            with col_train1:
                img_epochs = st.number_input("Epochs", min_value=5, max_value=200, value=20, step=5, key="img_epochs")
            with col_train2:
                img_batch = st.number_input("Batch size", min_value=8, max_value=128, value=32, step=8, key="img_batch")
            with col_train3:
                latent_dim = st.number_input("Latent dim", min_value=32, max_value=256, value=128, step=32, key="img_latent")

            if st.button("Start Image Training", type="primary", key="btn_train_image"):
                with st.spinner("Training DCGAN..."):
                    if TrainConfig and train_gan:
                        config = TrainConfig(
                            data_dir=str(image_real_dir),
                            output_dir=str(image_model_dir),
                            epochs=int(img_epochs),
                            batch_size=int(img_batch),
                            latent_dim=int(latent_dim),
                        )
                        result = train_gan(config)
                        st.session_state.image_model_path = result["model_path"]
                        st.success(f"Image GAN saved to `{result['model_path']}`")
                    else:
                        st.error("Image GAN training not available")

        st.divider()
        st.subheader("Generate Synthetic Images")
        model_path = st.session_state.get("image_model_path") or (default_model_path if default_model_path.exists() else None)

        if not torch_available:
            st.warning("Install the image extras to generate images.")
        elif model_path is None:
            st.info("Train the image GAN first to enable generation.")
        else:
            n_gen = st.slider("Number of images to generate", 4, 64, 16, 4, key="img_generate_count")
            if st.button("Generate Synthetic Images", type="primary", key="btn_generate_image"):
                with st.spinner(f"Generating {n_gen} images..."):
                    if gan_generate_images:
                        gan_generate_images(
                            model_path=model_path,
                            out_dir=str(image_synth_dir),
                            num_images=int(n_gen),
                        )
                        st.success(f"Synthetic images saved to `{image_synth_dir}`")
                    else:
                        st.error("Image generation not available")

        synth_images = sorted([
            p for p in image_synth_dir.glob("*.png")
        ])
        if synth_images:
            st.subheader("Synthetic Preview")
            cols = st.columns(6)
            for idx, path in enumerate(synth_images[:6]):
                with cols[idx]:
                    st.image(str(path), caption=path.name, use_column_width=True)
        else:
            st.info("No synthetic images yet. Train and generate to see results.")

st.sidebar.header("About")
st.sidebar.info("""
**Synthetic Healthcare Data Generator**

This application uses CTGAN (Conditional Tabular GAN) to generate privacy-preserving synthetic healthcare data.

**Features:**
- Generate realistic synthetic patient data
- Train custom CTGAN models
- Privacy evaluation metrics
- Statistical similarity analysis
- Download synthetic datasets

**Use Cases:**
- Research & Development
- Algorithm Testing
- Privacy-Preserving Analytics
- Medical Education
""")

st.sidebar.header("Quick Start")
st.sidebar.markdown("""
1. **Data**: Generate or upload dataset
2. **Train**: Train CTGAN model
3. **Generate**: Create synthetic data
4. **Evaluate**: Analyze quality & privacy
5. **Images**: (Optional) Train DCGAN for medical-style imagery
""")
