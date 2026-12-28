"""Streamlit app: upload a fish photo, get the most likely classes and similar fish."""
import streamlit as st
from PIL import Image, ImageOps

from fishfinder.core.predictor import FishPredictor
from fishfinder.utils.paths import INAT_RAW_DIR
from fishfinder.core.predictor import DEFAULT_INDEX


@st.cache_resource  # load the model and the index once, not on every page rerun
def load_predictor() -> FishPredictor:
    return FishPredictor(DEFAULT_INDEX)


st.set_page_config(page_title="Fish finder", layout="wide")
st.title("Freshwater fish identifier")
predictor = load_predictor()

uploaded = st.file_uploader("Upload a photo of a fish", type=["jpg", "jpeg", "png", "webp"])
if uploaded is not None:
    image = ImageOps.exif_transpose(Image.open(uploaded))
    with st.spinner("Analysing the photo..."):
        result = predictor.predict(image)

    left, right = st.columns([1, 2])
    with left:
        st.image(image, caption="Your photo", width='stretch')
    with right:
        if not result["confident"]:
            st.warning("The model is not sure about this photo. Treat the answer with caution.")
        for p in result["predictions"]:
            st.markdown(f"**{p['name_ru']}** ({p['name_en']}): {p['probability']:.0%}")
            st.progress(p["probability"])

    st.subheader("Similar fish")
    for col, s in zip(st.columns(len(result["similar"])), result["similar"]):
        with col:
            st.image(str(INAT_RAW_DIR / s["local_path"]), width='stretch')
            st.caption(f"{s['name_ru']} | similarity {s['similarity']:.2f}\n\n"
                       f"{s['attribution']} ({s['license']})")
            st.markdown(f"[iNaturalist]({s['observation_url']})")