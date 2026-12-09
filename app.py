
import streamlit as st
from PIL import Image
import io
import numpy as np

from algorithms.otsu_algorithm import otsu_threshold
from algorithms.niblack_algorithm import niblack_threshold
from algorithms.sauvola_algorithm import sauvola_threshold
from algorithms.bernsen_algorithm import bernsen_threshold
from algorithms.singh_algorithm import singh_threshold
from algorithms.white_rohrer_algorithm import white_rohrer_threshold
from algorithms.gatos_algorithm import estimate_background


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def to_pil_image(result):
    """Convert processed output into a PIL image."""

    if isinstance(result, Image.Image):
        return result

    return Image.fromarray(
        np.asarray(result).astype(np.uint8)
    )


def _save_image(image):
    """Convert image into downloadable PNG bytes."""

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    return buffer.getvalue()


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ImageLab",
    page_icon="🔬",
    layout="wide"
)


# --------------------------------------------------
# APPLICATION HEADING
# --------------------------------------------------

st.title("🔬 ImageLab")
st.subheader("Image Processing Laboratory")

st.write(
    "Upload an image and experiment with different "
    "image binarization algorithms."
)

st.info(
    "Available methods: Otsu, Niblack, Sauvola, "
    "Bernsen, Singh, White-Rohrer-style and "
    "Gatos background estimation."
)


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload your image",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file is not None:

    # Read uploaded image
    image = Image.open(uploaded_file).convert("RGB")

    # Convert image to grayscale
    gray_image = image.convert("L")

    st.success("Image uploaded successfully!")

    st.write("Image dimensions:", image.size)

    # Display original image
    st.subheader("Original Image")

    st.image(
        image,
        width="stretch"
    )

    st.divider()


    # --------------------------------------------------
    # ALGORITHM SELECTION
    # --------------------------------------------------

    st.subheader("Image Processing")

    algorithm = st.selectbox(
        "Select algorithm",
        [
            "Otsu Thresholding",
            "Niblack Thresholding",
            "Sauvola Thresholding",
            "Bernsen Thresholding",
            "Singh Thresholding",
            "White-Rohrer Thresholding",
            "Gatos Background Estimation"
        ]
    )


    # --------------------------------------------------
    # PROCESS IMAGE
    # --------------------------------------------------

    if st.button("Process Image", type="primary"):

        try:

            with st.spinner(f"Running {algorithm}..."):

                # ======================================
                # OTSU
                # ======================================

                if algorithm == "Otsu Thresholding":

                    result, threshold = otsu_threshold(
                        gray_image
                    )

                    st.write(
                        "Otsu Threshold:",
                        threshold
                    )

                    filename = "otsu_result.png"
                    caption = "Otsu Binary Image"


                # ======================================
                # NIBLACK
                # ======================================

                elif algorithm == "Niblack Thresholding":

                    result, mean_threshold = niblack_threshold(
                        gray_image,
                        window_size=15,
                        k=-0.2
                    )

                    st.write("Window size: 15 × 15")
                    st.write("k value: -0.2")

                    st.write(
                        "Mean threshold:",
                        round(mean_threshold, 2)
                    )

                    filename = "niblack_result.png"
                    caption = "Niblack Binary Image"


                # ======================================
                # SAUVOLA
                # ======================================

                elif algorithm == "Sauvola Thresholding":

                    result, mean_threshold = sauvola_threshold(
                        gray_image,
                        window_size=15,
                        k=0.2,
                        R=128
                    )

                    st.write("Window size: 15 × 15")
                    st.write("k value: 0.2")
                    st.write("R value: 128")

                    st.write(
                        "Mean threshold:",
                        round(mean_threshold, 2)
                    )

                    filename = "sauvola_result.png"
                    caption = "Sauvola Binary Image"


                # ======================================
                # BERNSEN
                # ======================================

                elif algorithm == "Bernsen Thresholding":

                    result = bernsen_threshold(
                        gray_image,
                        window_size=15,
                        contrast_threshold=15
                    )

                    st.write("Window size: 15 × 15")
                    st.write("Contrast threshold: 15")

                    filename = "bernsen_result.png"
                    caption = "Bernsen Binary Image"


                # ======================================
                # SINGH
                # ======================================

                elif algorithm == "Singh Thresholding":

                    result = singh_threshold(
                        np.array(gray_image),
                        window_size=15,
                        k=0.06
                    )

                    st.write("Window size: 15 × 15")
                    st.write("k value: 0.06")

                    filename = "singh_result.png"
                    caption = "Singh Thresholding Result"


                # ======================================
                # WHITE-ROHRER-STYLE
                # ======================================

                elif algorithm == "White-Rohrer Thresholding":

                    result = white_rohrer_threshold(
                        np.array(gray_image),
                        horizontal_factor=0.3,
                        vertical_factor=0.3,
                        bias=0.95
                    )

                    st.write("Horizontal factor: 0.3")
                    st.write("Vertical factor: 0.3")
                    st.write("Bias: 0.95")

                    st.info(
                        "Simplified White-Rohrer-style "
                        "implementation. This is not an exact "
                        "reproduction of the original 1983 method."
                    )

                    filename = "white_rohrer_result.png"
                    caption = "White-Rohrer-style Binary Image"


                # ======================================
                # GATOS BACKGROUND ESTIMATION
                # ======================================

                elif algorithm == "Gatos Background Estimation":

                    result = estimate_background(
                        np.array(gray_image),
                        sigma=15
                    )

                    st.write("Gaussian sigma: 15")

                    st.warning(
                        "This is Gaussian background estimation, "
                        "not the complete Gatos binarization method."
                    )

                    filename = "gatos_background.png"
                    caption = "Gatos Background Estimation"


            # ======================================
            # DISPLAY RESULTS
            # ======================================

            result_image = to_pil_image(result)

            st.success("Processing completed!")

            st.divider()

            st.subheader("Original vs Processed Image")

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    image,
                    caption="Original Image",
                    width="stretch"
                )

            with col2:

                st.image(
                    result_image,
                    caption=caption,
                    width="stretch"
                )


            # ======================================
            # DOWNLOAD RESULT
            # ======================================

            st.download_button(
                label="Download Processed Image",
                data=_save_image(result_image),
                file_name=filename,
                mime="image/png"
            )


        except Exception as error:

            st.error(
                f"Processing failed: {error}"
            )
