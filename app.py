
import streamlit as st
import pandas as pd
import numpy as np
import hashlib
import io

from PIL import Image
from pathlib import Path

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
PRODUCT_PATH = BASE_DIR / "makeup_products.csv"

# --------------------------------------------------
# LOAD PROJECT MODULES
# --------------------------------------------------

# Catch model-loading errors so the app can still display
# and report which component needs fixing.

face_function = None
skin_function = None
recommendation_function = None

face_error = None
skin_error = None
recommendation_error = None

try:
    from face_model import predict_face_shape
    face_function = predict_face_shape
except Exception as e:
    face_error = str(e)

try:
    from skin_model import analyze_skin_profile
    skin_function = analyze_skin_profile
except Exception as e:
    skin_error = str(e)

try:
    from recommender import recommend_products
    recommendation_function = recommend_products
except Exception as e:
    recommendation_error = str(e)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="BeautyMatch AI",
    page_icon="💄",
    layout="wide"
)

st.title("💄 BeautyMatch AI")

st.subheader(
    "Discover makeup recommendations tailored to you."
)

st.write(
    """
    BeautyMatch AI uses computer vision and machine learning
    to estimate your facial features, skin tone, and undertone
    and recommend makeup products based on your profile.
    """
)

st.divider()

# --------------------------------------------------
# LOAD PRODUCT DATA
# --------------------------------------------------

@st.cache_data
def load_products():
    return pd.read_csv(PRODUCT_PATH)

try:
    products = load_products()
except Exception as e:
    st.error(f"Could not load product dataset: {e}")
    st.stop()

# --------------------------------------------------
# SELFIE UPLOAD
# --------------------------------------------------

st.header("1. Upload Your Selfie")

st.write(
    "For best results, upload a clear, front-facing photo "
    "with natural lighting and minimal makeup."
)

uploaded_image = st.file_uploader(
    "Choose your selfie",
    type=["jpg", "jpeg", "png"]
)

if uploaded_image is not None:

    image_bytes = uploaded_image.getvalue()

    image_hash = hashlib.md5(image_bytes).hexdigest()

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    image_array = np.array(image)

    st.image(
        image,
        caption="Your uploaded selfie",
        width=350
    )

    # --------------------------------------------------
    # ANALYZE IMAGE
    # --------------------------------------------------

    if st.button("Analyze My Beauty Profile", type="primary"):

        face_shape = None
        skin_profile = None

        with st.spinner("Analyzing your selfie..."):

            if face_function is not None:
                try:
                    face_shape = face_function(image_array)
                except Exception as e:
                    st.error(f"Face analysis failed: {e}")

            if skin_function is not None:
                try:
                    skin_profile = skin_function(image_array)
                except Exception as e:
                    st.error(f"Skin analysis failed: {e}")

        st.session_state["analysis_hash"] = image_hash
        st.session_state["face_shape"] = face_shape
        st.session_state["skin_profile"] = skin_profile

    # --------------------------------------------------
    # DISPLAY ANALYSIS RESULTS
    # --------------------------------------------------

    if st.session_state.get("analysis_hash") == image_hash:

        face_shape = st.session_state.get("face_shape")
        skin_profile = st.session_state.get("skin_profile")

        st.divider()

        st.header("2. Your Beauty Profile")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Face Shape")

            if face_shape:
                st.success(str(face_shape))
            else:
                st.warning("Face shape could not be identified.")

                if face_error:
                    st.caption(f"Model issue: {face_error}")

        with col2:
            st.subheader("Skin Profile")

            if skin_profile:
                st.success("Skin analysis complete!")

                st.write(
                    "**Estimated Skin Tone:**",
                    skin_profile["skin_tone"]
                )

                st.write(
                    "**Estimated Undertone:**",
                    skin_profile["undertone"]
                )

                st.write(
                    "**Estimated RGB:**",
                    skin_profile["rgb"]
                )

            else:
                st.warning("Skin profile could not be identified.")

                if skin_error:
                    st.caption(f"Model issue: {skin_error}")

        # --------------------------------------------------
        # USER PREFERENCES
        # --------------------------------------------------

        st.divider()

        st.header("3. Your Makeup Preferences")

        col1, col2 = st.columns(2)

        with col1:

            category = st.selectbox(
                "Product Category",
                [
                    "All",
                    "Foundation",
                    "Concealer",
                    "Blush",
                    "Lipstick",
                    "Lip Gloss",
                    "Mascara"
                ]
            )

            finish = st.selectbox(
                "Preferred Finish",
                [
                    "Any",
                    "Matte",
                    "Dewy",
                    "Natural",
                    "Satin",
                    "Velvet",
                    "Shimmer",
                    "Metallic",
                    "Radiant",
                    "Glossy"
                ]
            )

        with col2:

            coverage = st.selectbox(
                "Preferred Coverage",
                [
                    "Any",
                    "Sheer",
                    "Light",
                    "Medium",
                    "Full",
                    "Buildable"
                ]
            )

            max_price = st.slider(
                "Maximum Budget ($)",
                min_value=5,
                max_value=150,
                value=50,
                step=5
            )

        # --------------------------------------------------
        # PRODUCT RECOMMENDATIONS
        # --------------------------------------------------

        st.divider()

        st.header("4. Your Personalized Recommendations")

        if skin_profile and recommendation_function:

            recommendations = recommendation_function(
                products=products,
                skin_profile=skin_profile,
                category=category,
                finish=finish,
                coverage=coverage,
                max_price=max_price,
                top_n=5
            )

            if recommendations.empty:

                st.warning(
                    "No products matched your preferences. "
                    "Try increasing your budget or changing filters."
                )

            else:

                st.write(
                    f"Found {len(recommendations)} recommendations "
                    "for your beauty profile."
                )

                st.caption(
                    "Match scores are prototype ranking scores, "
                    "not probabilities or guarantees of shade compatibility."
                )

                for rank, (_, product) in enumerate(
                    recommendations.iterrows(),
                    start=1
                ):

                    with st.container(border=True):

                        st.subheader(
                            f"{rank}. {product['product_name']}"
                        )

                        st.write(
                            f"**Brand:** {product['brand']}"
                        )

                        st.write(
                            f"**Shade:** {product['shade_name']}"
                        )

                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.metric(
                                "Price",
                                f"${product['price_usd']:.2f}"
                            )

                        with col2:
                            rating = product.get("rating")

                            st.metric(
                                "Rating",
                                f"{rating}/5" if pd.notna(rating)
                                else "Not available"
                            )

                        with col3:
                            st.metric(
                                "Match Score",
                                f"{product['match_score']:.1f}/100"
                            )

                        description = product.get("description")

                        if pd.notna(description):
                            st.write(description)

                        source_url = product.get("source_url")

                        if (
                            pd.notna(source_url)
                            and str(source_url).startswith("https://")
                        ):
                            st.markdown(
                                f"[View Product]({source_url})"
                            )

        elif not skin_profile:

            st.info(
                "A successful skin analysis is needed "
                "to generate personalized recommendations."
            )

        elif recommendation_error:

            st.error(
                f"Recommendation engine could not load: "
                f"{recommendation_error}"
            )

# --------------------------------------------------
# MODEL STATUS
# --------------------------------------------------

with st.expander("Technical Model Status"):

    st.write(
        "Face model:",
        "Loaded" if face_function else "Not loaded"
    )

    st.write(
        "Skin model:",
        "Loaded" if skin_function else "Not loaded"
    )

    st.write(
        "Recommendation engine:",
        "Loaded" if recommendation_function else "Not loaded"
    )

    if face_error:
        st.error(f"Face model error: {face_error}")

    if skin_error:
        st.error(f"Skin model error: {skin_error}")

    if recommendation_error:
        st.error(f"Recommendation error: {recommendation_error}")

# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.divider()

st.caption(
    """
    BeautyMatch AI is a prototype. Skin tone and undertone
    estimates can be affected by lighting, camera settings,
    and makeup. Product shade compatibility depends on the
    quality of the underlying dataset. Recommendations
    should be independently verified.
    """
)
