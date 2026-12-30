from pathlib import Path
import streamlit as st
from pipeline import generate_stl_from_image

st.set_page_config(page_title="Foto a STL (Portable)", layout="centered")
st.title("Foto a STL — Generador Portable")
st.caption("Sube una foto, enviala a Hunyuan3D-2 y descarga un .STL escalado para laminador.")

uploaded = st.file_uploader("Imagen (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])

col1, col2 = st.columns(2)
with col1:
    space_id = st.text_input("Hugging Face Space ID", value="tencent/Hunyuan3D-2")
    api_name = st.text_input("API Name", value="/shape_generation")
    remove_bg = st.checkbox("Quitar fondo (rembg en Space)", value=True)
with col2:
    height_mm = st.number_input("Altura objetivo (mm)", min_value=20.0, max_value=300.0, value=120.0, step=5.0)
    steps = st.slider("Steps", min_value=10, max_value=60, value=30, step=5)
    octree_res = st.slider("Resolucion octree", min_value=128, max_value=384, value=256, step=64)

hf_token = st.text_input("HF Token (opcional)", type="password")

logs = []
log_box = st.empty()


def log_cb(msg: str) -> None:
    logs.append(msg)
    log_box.code("\n".join(logs), language="text")


if uploaded and st.button("Generar STL", type="primary"):
    try:
        with st.spinner("Procesando..."):
            stl_path = generate_stl_from_image(
                image_bytes=uploaded.getvalue(),
                space_id=space_id,
                hf_token=hf_token,
                api_name=api_name,
                remove_bg=remove_bg,
                steps=steps,
                octree_resolution=octree_res,
                target_height_mm=float(height_mm),
                log=log_cb,
            )
        st.success("STL generado correctamente.")
        data = Path(stl_path).read_bytes()
        st.download_button(
            label="Descargar figura_3d.stl",
            data=data,
            file_name="figura_3d.stl",
            mime="application/octet-stream",
        )
    except Exception as exc:
        st.error(f"Error: {exc}")