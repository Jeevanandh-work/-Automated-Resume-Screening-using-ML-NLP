import streamlit as st
import os
from resume_analyzer import cvanalysis

# App title
st.title("Resume Screening Web App")

# File uploader
uploaded_file = st.file_uploader("Upload Resume", type=["pdf", "docx"])

if uploaded_file is not None:
    # Create uploads folder if not exists
    os.makedirs("uploads", exist_ok=True)
    file_path = os.path.join("uploads", uploaded_file.name)

    # Save the uploaded file
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.info("Analyzing your resume... Please wait.")

    # Call the analysis function (now returns 5 values)
    resume, text, categories, score, total_score = cvanalysis(
        file_path, file_path.replace(".pdf", ".png")
    )

    # Display results
    st.subheader("Resume Analysis Results")
    st.write("**Predicted Categories:**", categories)
    st.write("**Keyword Scores:**", score.to_dict())
    st.write(f"**Total Resume Score:** {total_score}")

    # Show generated skill distribution pie chart
    image_path = file_path.replace(".pdf", ".png")
    if os.path.exists(image_path):
        st.image(image_path, caption="Resume Skill Distribution")

    # Display a sample text preview
    with st.expander("View Extracted Resume Text"):
        st.write(text[:1500] + "..." if len(text) > 1500 else text)
