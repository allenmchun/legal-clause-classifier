import streamlit as st
import pandas as pd
import altair as alt 
import os
from setfit import SetFitModel

st.set_page_config(page_title="Legal Clause Classifier", layout="centered")

# backend
@st.cache_resource
def load_classifier():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "my_legal_model")
    
    if not os.path.exists(model_path):
        st.error(f"Error: Could not find model folder at: {model_path}")
        st.stop()

    return SetFitModel.from_pretrained(model_path)

def get_prediction(model, text):
    preds = model.predict_proba([text])[0]
    
    known_classes = sorted([
        "Indemnity", 
        "Termination", 
        "Confidentiality", 
        "Liability",    
        "Force Majeure"
    ])
    
    df = pd.DataFrame({
        'Category': known_classes,
        'Probability': preds
    })
    
    df = df.sort_values(by='Probability', ascending=False)
    return df.iloc[0]['Category'], df.iloc[0]['Probability'], df

# app
def page_classifier():
    st.title("Legal Clause Classifier")
    st.write("Paste a contract clause below to classify it using AI.")

    with st.spinner("Loading AI Model..."):
        classifier = load_classifier()

    user_text = st.text_area("Legal Text Input:", height=150)

    if st.button("Analyze Clause"):
        if not user_text.strip():
            st.warning("⚠️ Please enter some text before analyzing.")
        else:
            top_label, top_score, chart_data = get_prediction(classifier, user_text)

            st.divider()
            
            # output
            st.subheader("Classification Result")
            if top_score > 0.6:
                st.success(f"**Category:** {top_label} (Confidence: {top_score:.1%})")
            elif top_score > 0.4:
                st.info(f"**Category:** {top_label} (Moderate Confidence: {top_score:.1%})")
            else:
                st.error(f"**Flag:** Potentially Vague or Unclear (Confidence: {top_score:.1%})")

            # chart
            st.subheader("Probability Distribution")
            chart = alt.Chart(chart_data).mark_bar().encode(
                x=alt.X('Probability', axis=alt.Axis(format='%')), 
                y=alt.Y('Category', sort='-x'), 
                color=alt.Color('Probability', legend=None),
                tooltip=['Category', alt.Tooltip('Probability', format='.1%')]
            ).properties(height=300)
            
            st.altair_chart(chart, use_container_width=True)

# methodology
def page_explanation():
    st.title("Methodology")
    
    st.markdown("""
    ### SetFit
    This application uses **SetFit (Sentence Transformer Fine-tuning)**, a framework designed for high-accuracy text classification with limited labeled data.
    
    Unlike standard models that rely on keyword matching (e.g., looking for "liable"), this model converts text into **semantic vectors** (embeddings) to understand context.

    ---
    ### Training the Model
    The model is built on three core mathematical concepts:
    
    #### Sentence Embeddings
    The model maps every legal clause into a 768-dimensional vector space. Clauses with similar legal meanings are mapped to points that are geometrically close to each other.
    
    $$ f(\\text{text}) \\rightarrow \\mathbf{v} \\in \\mathbb{R}^{768} $$
    
    #### Cosine Similarity
    To decide if a user's input matches a known category (e.g., "Indemnity"), the model calculates the angle between their vectors using **Cosine Similarity**. A result of 1.0 means identical meaning; 0.0 means unrelated.
    
    $$ \\text{similarity}(\\mathbf{A}, \\mathbf{B}) = \\frac{\\mathbf{A} \\cdot \\mathbf{B}}{\\|\\mathbf{A}\\| \\|\\mathbf{B}\\|} $$

    #### Contrastive Learning (Siamese Networks)
    The model uses a **Siamese Network** architecture during training. It looks at pairs of sentences from the dataset and adjusts its weights to minimize **Contrastive Loss**:
    * **Pull Together:** If two clauses are the same type (e.g., both "Force Majeure"), it minimizes the distance between them.
    * **Push Apart:** If they are different types, it maximizes the distance.
    
    $$ L = \\sum (1 - y) \cdot (\\text{sim}(u, v))^2 + y \cdot (1 - \\text{sim}(u, v))^2 $$
    
    *(where $y=1$ for similar pairs and $y=0$ for dissimilar pairs)*
    """)

    st.markdown("""
    ---
    ### Final Output
    Once the sentence is converted into a vector, a **Logistic Regression** classifier calculates the probability that the vector belongs to each of the 5 categories:
    
    1. **Indemnity**
    2. **Termination**
    3. **Confidentiality**
    4. **Liability**
    5. **Force Majeure**
    """)
    
    st.info("ℹ️ This model runs locally on your machine, ensuring data privacy.")

def main():
    # sidebar navigation
    st.sidebar.title("Navigation")
    selection = st.sidebar.radio("", ["App", "Methodology"])

    if selection == "App":
        page_classifier()
    else:
        page_explanation()

if __name__ == "__main__":
    main()