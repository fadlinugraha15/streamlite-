import streamlit as st
import numpy as np
import os
from PIL import Image
import io
import time

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Deteksi Pneumonia X-Ray",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a73e8;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.4rem;
        font-weight: 700;
        margin-top: 1rem;
    }
    .result-pneumonia {
        background-color: #fce8e6;
        border: 2px solid #e53935;
        color: #b71c1c;
    }
    .result-normal {
        background-color: #e6f4ea;
        border: 2px solid #43a047;
        color: #1b5e20;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #dee2e6;
    }
    .metric-label { font-size: 0.85rem; color: #666; }
    .metric-value { font-size: 1.6rem; font-weight: 700; color: #1a73e8; }
    .info-box {
        background-color: #e8f0fe;
        border-left: 4px solid #1a73e8;
        padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0;
        margin: 0.8rem 0;
        font-size: 0.9rem;
    }
    .warning-box {
        background-color: #fff8e1;
        border-left: 4px solid #f9a825;
        padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0;
        margin: 0.8rem 0;
        font-size: 0.9rem;
    }
    .stProgress > div > div { background-color: #1a73e8; }
</style>
""", unsafe_allow_html=True)


# ── Model loader (cached) ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(model_path: str, model_name: str):
    """Load a Keras .h5 model. Returns (model, error_msg)."""
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        return model, None
    except Exception as e:
        return None, str(e)


# ── Image preprocessor ─────────────────────────────────────────────────────────
def preprocess_image(image: Image.Image, img_size: int = 224) -> np.ndarray:
    """Resize, convert to RGB, normalise → (1, H, W, 3)."""
    img = image.convert("RGB").resize((img_size, img_size))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


# ── Prediction ─────────────────────────────────────────────────────────────────
def predict(model, img_array: np.ndarray, threshold: float = 0.5):
    """Return (label, confidence, raw_prob)."""
    prob = float(model.predict(img_array, verbose=0)[0][0])
    label = "PNEUMONIA" if prob >= threshold else "NORMAL"
    confidence = prob if prob >= threshold else 1 - prob
    return label, confidence, prob


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/color/96/lungs.png", width=80)
    st.markdown("## ⚙️ Pengaturan")
    st.divider()

    # ── Model file upload ──────────────────────────────────────────────────────
    st.markdown("### 📂 Model (.h5)")
    uploaded_model = st.file_uploader(
        "Upload file model terlatih",
        type=["h5"],
        help="Upload file .h5 hasil training (VGG16, ResNet50, DenseNet121, EfficientNetB0, atau Scratch)",
    )

    model_name_input = st.text_input(
        "Nama Model",
        value="Model",
        help="Nama arsitektur model yang digunakan",
    )

    st.divider()

    # ── Threshold ──────────────────────────────────────────────────────────────
    threshold = st.slider(
        "🎚️ Threshold Klasifikasi",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05,
        help="Nilai di atas threshold → PNEUMONIA",
    )
    st.caption(f"Prediksi PNEUMONIA jika probabilitas ≥ **{threshold:.2f}**")

    st.divider()

    # ── Image size ─────────────────────────────────────────────────────────────
    img_size = st.selectbox("🖼️ Ukuran Input Gambar", [224, 256, 299], index=0)

    st.divider()
    st.markdown("""
    <div style='font-size:0.8rem; color:#888; text-align:center;'>
    Fadli Nugraha Asfino<br>
    Deteksi Pneumonia X-Ray<br>Deep Learning · Transfer Learning
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="main-title">🫁 Deteksi Pneumonia pada Citra X-Ray</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Menggunakan Deep Learning Berbasis Transfer Learning</div>', unsafe_allow_html=True)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_pred, tab_batch, tab_info = st.tabs(["🔍 Prediksi Gambar", "📦 Prediksi Batch", "📖 Tentang Model"])


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 – Single prediction
# ══════════════════════════════════════════════════════════════════════════════
with tab_pred:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown("### 📤 Upload Citra X-Ray")
        uploaded_img = st.file_uploader(
            "Pilih file gambar",
            type=["jpg", "jpeg", "png"],
            key="single_img",
            help="Format: JPG / JPEG / PNG",
        )

        if uploaded_img:
            image = Image.open(uploaded_img)
            st.image(image, caption=f"Gambar: {uploaded_img.name}", use_container_width=True)

            # Image info
            st.markdown(f"""
            <div class="info-box">
            📐 Ukuran asli: <b>{image.size[0]} × {image.size[1]} px</b><br>
            🎨 Mode: <b>{image.mode}</b><br>
            📁 File: <b>{uploaded_img.name}</b>
            </div>
            """, unsafe_allow_html=True)

    with col_right:
        st.markdown("### 🤖 Hasil Prediksi")

        if not uploaded_model:
            st.markdown("""
            <div class="warning-box">
            ⚠️ <b>Model belum diupload.</b><br>
            Silakan upload file <code>.h5</code> model terlatih di sidebar kiri.
            </div>
            """, unsafe_allow_html=True)

        elif not uploaded_img:
            st.info("📂 Upload citra X-ray terlebih dahulu untuk memulai prediksi.")

        else:
            # Save model to temp and load
            model_bytes = uploaded_model.read()
            tmp_path = f"/tmp/{uploaded_model.name}"
            with open(tmp_path, "wb") as f:
                f.write(model_bytes)

            with st.spinner("⏳ Memuat model..."):
                model, err = load_model(tmp_path, model_name_input)

            if err:
                st.error(f"❌ Gagal memuat model:\n```\n{err}\n```")
            else:
                st.success(f"✅ Model **{model_name_input}** berhasil dimuat!")

                if st.button("🔍 Jalankan Prediksi", type="primary", use_container_width=True):
                    with st.spinner("🧠 Menganalisis gambar..."):
                        img_array = preprocess_image(image, img_size)
                        t0 = time.time()
                        label, confidence, raw_prob = predict(model, img_array, threshold)
                        elapsed = time.time() - t0

                    # Result box
                    box_class = "result-pneumonia" if label == "PNEUMONIA" else "result-normal"
                    icon = "🔴" if label == "PNEUMONIA" else "🟢"
                    st.markdown(
                        f'<div class="result-box {box_class}">{icon} {label}</div>',
                        unsafe_allow_html=True,
                    )

                    # Metrics
                    st.markdown("#### 📊 Metrik Prediksi")
                    m1, m2, m3 = st.columns(3)
                    with m1:
                        st.markdown(f"""
                        <div class="metric-card">
                        <div class="metric-label">Confidence</div>
                        <div class="metric-value">{confidence*100:.1f}%</div>
                        </div>""", unsafe_allow_html=True)
                    with m2:
                        st.markdown(f"""
                        <div class="metric-card">
                        <div class="metric-label">Prob. Pneumonia</div>
                        <div class="metric-value">{raw_prob*100:.1f}%</div>
                        </div>""", unsafe_allow_html=True)
                    with m3:
                        st.markdown(f"""
                        <div class="metric-card">
                        <div class="metric-label">Waktu Inferensi</div>
                        <div class="metric-value">{elapsed*1000:.0f} ms</div>
                        </div>""", unsafe_allow_html=True)

                    # Probability bar
                    st.markdown("#### 📈 Probabilitas Kelas")
                    st.markdown("**Normal**")
                    st.progress(1 - raw_prob)
                    st.caption(f"{(1-raw_prob)*100:.2f}%")
                    st.markdown("**Pneumonia**")
                    st.progress(raw_prob)
                    st.caption(f"{raw_prob*100:.2f}%")

                    # Clinical note
                    if label == "PNEUMONIA":
                        st.markdown("""
                        <div class="warning-box">
                        ⚠️ <b>Indikasi Pneumonia Terdeteksi.</b> Segera konsultasikan dengan dokter atau tenaga medis
                        untuk pemeriksaan lebih lanjut. Hasil ini hanya alat bantu, bukan diagnosis medis resmi.
                        </div>""", unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="info-box">
                        ✅ <b>Tidak Terdeteksi Pneumonia.</b> Citra X-ray tampak normal berdasarkan model.
                        Tetap konsultasikan dengan dokter untuk kepastian medis.
                        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 – Batch prediction
# ══════════════════════════════════════════════════════════════════════════════
with tab_batch:
    st.markdown("### 📦 Prediksi Beberapa Gambar Sekaligus")

    batch_imgs = st.file_uploader(
        "Upload beberapa gambar X-ray",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_imgs",
    )

    if not uploaded_model:
        st.markdown("""
        <div class="warning-box">
        ⚠️ Upload model <code>.h5</code> di sidebar terlebih dahulu.
        </div>""", unsafe_allow_html=True)
    elif batch_imgs:
        if st.button("🚀 Proses Semua Gambar", type="primary"):
            # Load model
            model_bytes = uploaded_model.read()
            tmp_path = f"/tmp/{uploaded_model.name}"
            with open(tmp_path, "wb") as f:
                f.write(model_bytes)
            model, err = load_model(tmp_path, model_name_input)

            if err:
                st.error(f"Gagal memuat model: {err}")
            else:
                results = []
                prog = st.progress(0, text="Memproses gambar...")

                for i, img_file in enumerate(batch_imgs):
                    img = Image.open(img_file)
                    arr = preprocess_image(img, img_size)
                    label, conf, prob = predict(model, arr, threshold)
                    results.append({
                        "Nama File": img_file.name,
                        "Prediksi": label,
                        "Confidence (%)": f"{conf*100:.2f}",
                        "Prob. Pneumonia (%)": f"{prob*100:.2f}",
                    })
                    prog.progress((i + 1) / len(batch_imgs), text=f"Memproses {i+1}/{len(batch_imgs)}")

                prog.empty()

                # Summary
                total = len(results)
                n_pneumonia = sum(1 for r in results if r["Prediksi"] == "PNEUMONIA")
                n_normal = total - n_pneumonia

                c1, c2, c3 = st.columns(3)
                c1.metric("Total Gambar", total)
                c2.metric("🔴 Pneumonia", n_pneumonia)
                c3.metric("🟢 Normal", n_normal)

                # Table
                import pandas as pd
                df = pd.DataFrame(results)
                st.dataframe(df, use_container_width=True, hide_index=True)

                # Download CSV
                csv = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Hasil (CSV)",
                    data=csv,
                    file_name="hasil_prediksi_pneumonia.csv",
                    mime="text/csv",
                )

                # Thumbnails
                st.markdown("#### 🖼️ Preview Hasil")
                cols = st.columns(min(4, total))
                for i, (img_file, result) in enumerate(zip(batch_imgs, results)):
                    with cols[i % 4]:
                        img = Image.open(img_file)
                        st.image(img, use_container_width=True)
                        color = "🔴" if result["Prediksi"] == "PNEUMONIA" else "🟢"
                        st.caption(f"{color} {result['Prediksi']} ({result['Confidence (%)']}%)")
    else:
        st.info("Upload beberapa gambar X-ray untuk prediksi batch.")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 – Info
# ══════════════════════════════════════════════════════════════════════════════
with tab_info:
    st.markdown("### 📖 Tentang Proyek & Model")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("""
        #### 🧠 Arsitektur Model
        Proyek ini melatih dan membandingkan **5 model** untuk klasifikasi biner
        pneumonia vs normal pada citra X-ray paru-paru:

        | Model | Tipe | Pretrained |
        |---|---|---|
        | VGG16 | Transfer Learning | ImageNet |
        | ResNet50 | Transfer Learning | ImageNet |
        | DenseNet121 | Transfer Learning | ImageNet |
        | EfficientNetB0 | Transfer Learning | ImageNet |
        | CNN Scratch | From Scratch | — |

        #### 📐 Spesifikasi Input
        - Ukuran gambar: **224 × 224 px** (default)
        - Channel: **RGB**
        - Normalisasi: **[0, 1]**
        """)

    with col_b:
        st.markdown("""
        #### 🏋️ Konfigurasi Training
        - **Loss:** Binary Crossentropy
        - **Optimizer:** Adam (lr=0.0001)
        - **Callbacks:** EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
        - **Max Epochs:** 30
        - **Augmentasi:** Rotasi, Shift, Zoom, Flip Horizontal
        - **Validation Split:** 20%

        #### 📊 Metrik Evaluasi
        - Accuracy, Precision, Recall (Sensitivity)
        - F1-Score, Specificity
        - Confusion Matrix
        """)

    st.divider()
    st.markdown("""
    #### ⚠️ Disclaimer
    Aplikasi ini merupakan **alat bantu pendukung** berbasis kecerdasan buatan, bukan pengganti
    diagnosis medis profesional. Hasil prediksi harus selalu dikonsultasikan dengan dokter
    atau tenaga medis yang berwenang.

    **Penulis:** Fadli Nugraha Asfino  
    **Teknologi:** TensorFlow / Keras · Transfer Learning · Streamlit
    """)

    # Model info (if loaded)
    if uploaded_model:
        st.divider()
        st.markdown("#### 🔎 Informasi Model yang Diupload")
        model_bytes = uploaded_model.read()
        tmp_path = f"/tmp/{uploaded_model.name}"
        with open(tmp_path, "wb") as f:
            f.write(model_bytes)
        model, err = load_model(tmp_path, model_name_input)
        if model:
            buf = io.StringIO()
            model.summary(print_fn=lambda x: buf.write(x + "\n"))
            st.code(buf.getvalue(), language="text")
        else:
            st.error(f"Tidak bisa memuat model: {err}")
