import streamlit as st
import plotly.graph_objects as go
import pandas as pd

# define paths to data
EMBEDDINGS_PATH = "data/embeddings/company_embeddings.parquet"
EMBEDDINGS_2D_PATH = "data/embeddings/company_embeddings_2d.parquet"
SIMILARITY_PATH = "data/processed/cosine_similarity_matrix.parquet"
METADATA_PATH = "data/interim/sec_business_dataset.parquet"

# set page config and title
st.set_page_config(layout="wide")
st.title("Company Similarity Explorer")

@st.cache_data
def load_data():
    """
    Function to load necessary data
    """

    embeddings_2d = pd.read_parquet(EMBEDDINGS_2D_PATH)
    similarity = pd.read_parquet(SIMILARITY_PATH)
    metadata = pd.read_parquet(METADATA_PATH)

    metadata = metadata.set_index("cik")

    return embeddings_2d, similarity, metadata


embeddings_2d, similarity, metadata = load_data()

# set company input
search_options = metadata["company_name"].fillna("") + " (" + metadata["ticker"].fillna("") + ")"

selected_label = st.selectbox(
    "Search for a company",
    options=search_options.sort_values().tolist(),
    index=None,
    placeholder="Select a company ..."
)

# extract cik of selected company
selected_idx = None
if selected_label is not None:
    selected_idx = search_options[search_options == selected_label].index[0]

# display company description
if selected_idx is not None:
    st.subheader("Business Description")

    description = metadata.loc[selected_idx, "business_description"][:1000]

    if pd.notna(description):
        st.write(description)
    else:
        st.info("No business description available.")

# display company in embedding space via scatter plot
st.subheader("Company Position (2D Embeddings)")

plot_df = embeddings_2d.copy()
plot_df["selected"] = plot_df.index == selected_idx

def create_company_scatter_plot(embeddings_2d, metadata, selected_cik):
    """
    Creates a Plotly scatter plot of 2D embeddings.

    Highlights selected company and shows company name on hover.
    """

    df = embeddings_2d.copy()

    # merge metadata for hover info
    df = pd.merge(
        df,
        metadata[["company_name", "ticker"]],
        how="left",
        left_on="cik",
        right_index=True
    )

    # split selected vs others
    selected_df = df[df["cik"] == selected_cik]
    others_df = df[df["cik"] != selected_cik]

    # base scatter (all companies)
    trace_others = go.Scatter(
        x=others_df["x"],
        y=others_df["y"],
        mode="markers",
        marker=dict(
            size=6,
            opacity=0.6
        ),
        text=others_df["company_name"],
        hovertemplate="<b>%{text}</b><br>Ticker: %{customdata}<extra></extra>",
        customdata=others_df["ticker"],
        name="Companies"
    )

    # highlighted company
    trace_selected = go.Scatter(
        x=selected_df["x"],
        y=selected_df["y"],
        mode="markers",
        marker=dict(
            size=12,
            symbol="circle",
            line=dict(width=2),
            color="red"
        ),
        text=selected_df["company_name"],
        hovertemplate="<b>%{text}</b><br>Ticker: %{customdata}<extra></extra>",
        customdata=selected_df["ticker"],
        name="Selected"
    )

    fig = go.Figure(data=[trace_others, trace_selected])

    fig.update_layout(
        title="Company Embedding Space (2D)",
        xaxis_title="Embedding Dimension 1",
        yaxis_title="Embedding Dimension 2",
        showlegend=False,
        height=600
    )

    return fig

fig = create_company_scatter_plot(
    embeddings_2d=embeddings_2d,
    metadata=metadata,
    selected_cik=selected_idx
)

st.plotly_chart(fig)

# display table showing 20 most similar companies
st.subheader("Top 20 Most Similar Companies")

if selected_idx is not None:

    sim_scores = similarity.loc[selected_idx].sort_values(ascending=False)
    top_20 = sim_scores.iloc[1:21]

    result_df = pd.DataFrame({
        "cik": top_20.index,
        "similarity": top_20.values
    })

    result_df = result_df.join(
        metadata[["company_name", "business_description"]],
        on="cik"
    )

    result_df = result_df[[
        "company_name",
        "similarity",
        "business_description"
    ]]

    result_df = result_df.rename(columns={
        "company_name": "Company",
        "similarity": "Similarity Score",
        "business_description": "Business Description"
    })

    st.dataframe(result_df.reset_index(drop=True))

else:
    st.info("Select a company to view most similar companies.")
