
import streamlit as st
from PIL import Image
from algorithms.otsu_algorithm import otsu_threshold
from algorithms.niblack_algorithm import niblack_threshold
from algorithms.sauvola_algorithm import sauvola_threshold
from algorithms.bernsen_algorithm import bernsen_threshold
import io


def _save_image(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


st.set_page_config(
    page_title="ImageLab",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 ImageLab")
st.subheader("Image Processing Laboratory")

st.write(
    "Upload an image and experiment with "
    "different image processing algorithms."
)

uploaded_file = st.file_uploader(
    "Upload your image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.success("Image uploaded successfully!")

    st.write("Image dimensions:", image.size)

    st.subheader("Original Image")
    st.image(image, width="stretch")

    st.divider()

    st.subheader("Image Processing")

    algorithm = st.selectbox(
        "Select algorithm",
        [
            "Otsu Thresholding",
            "Niblack Thresholding",
            "Sauvola Thresholding",
            "Bernsen Thresholding"
        ]
    )

    if st.button("Process Image"):

        if algorithm == "Otsu Thresholding":

            with st.spinner("Running Otsu algorithm..."):
                result, threshold = otsu_threshold(image)

            st.write("Otsu Threshold:", threshold)

            filename = "otsu_result.png"
            caption = "Otsu Binary Image"

        elif algorithm == "Niblack Thresholding":

            with st.spinner("Running Niblack algorithm..."):
                result, mean_threshold = niblack_threshold(
                    image,
                    window_size=15,
                    k=-0.2
                )

            st.write("Window size: 15 × 15")
            st.write("k value: -0.2")
            st.write("Mean threshold:", round(mean_threshold, 2))

            filename = "niblack_result.png"
            caption = "Niblack Binary Image"

        elif algorithm == "Sauvola Thresholding":

            with st.spinner("Running Sauvola algorithm..."):
                result, mean_threshold = sauvola_threshold(
                    image,
                    window_size=15,
                    k=0.2,
                    R=128
                )

            st.write("Window size: 15 × 15")
            st.write("k value: 0.2")
            st.write("R value: 128")
            st.write("Mean threshold:", round(mean_threshold, 2))

            filename = "sauvola_result.png"
            caption = "Sauvola Binary Image"

        elif algorithm == "Bernsen Thresholding":

            with st.spinner("Running Bernsen algorithm..."):
                result = bernsen_threshold(
                    image,
                    window_size=15,
                    contrast_threshold=15
                )

            st.write("Window size: 15 × 15")
            st.write("Contrast threshold: 15")

            filename = "bernsen_result.png"
            caption = "Bernsen Binary Image"

        st.success("Processing completed!")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Original Image",
                width="stretch"
            )

        with col2:
            st.image(
                result,
                caption=caption,
                width="stretch"
            )

        st.download_button(
            label="Download Processed Image",
            data=_save_image(result),
            file_name=filename,
            mime="image/png"
        )
