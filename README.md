# Company Embeddings for Similarity Analysis

This project constructs a continuous similarity metric between publicly traded companies by leveraging natural language processing on business descriptions extracted from SEC 10-K filings. Using Sentence-BERT, textual disclosures are transformed into dense vector representations that capture underlying business characteristics beyond rigid industry classifications.

The pipeline ingests SEC data, cleans and standardizes company descriptions, generates embeddings, reduces dimensionality for visualization, and computes pairwise similarity scores. The resulting framework enables an objective, data-driven approach to measuring how closely related firms are in a continuous embedding space.

## Interactive Application

The project includes a Streamlit-based application that allows users to explore the embedding space interactively. Users can search for a company, visualize its position in the 2D embedding space, and examine its most similar peers based on cosine similarity.

## Project Structure

- src/
  - ingestion: SEC data ingestion (ticker universe + 10-K extraction)
  - processing: Text cleaning and preprocessing
  - embeddings: Sentence-BERT embedding generation
  - similarity: Cosine similarity computation
  - pipeline: End-to-end orchestration script
  - app: Interactive Streamlit application