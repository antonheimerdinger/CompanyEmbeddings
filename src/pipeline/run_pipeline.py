import logging
import pandas as pd

from src.ingestion.sec_ticker_universe import SECTickerUniverse
from src.ingestion.data_loader import DataLoader
from src.processing.data_cleaner import SECBusinessTextCleaner
from src.embeddings.embedder import Embedder
from src.similarity.similarity import SimilarityCalculator

logging.getLogger("edgar").setLevel(logging.WARNING)
logging.getLogger("edgar.documents").setLevel(logging.WARNING)
logging.getLogger("edgar.core").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


class SECPipelineRunner:
    """
    Full end-to-end pipeline:
    1) get ticker universe
    2) 10-K data extraction
    3) data cleaning
    4) embeddings generation
    5) similarity calculation
    """

    def __init__(self, user_agent: str):
        self.user_agent = user_agent

        self.cleaner = SECBusinessTextCleaner()
        self.embedder = Embedder()
        self.similarity = SimilarityCalculator()

    def load_universe(self) -> pd.DataFrame:
        # load the SEC ticker universe

        logger.info("Loading SEC ticker universe...")

        universe = SECTickerUniverse().to_dataframe()

        universe = universe.iloc[:1000]

        logger.info(f"Universe loaded: {len(universe):,} companies")

        return universe

    def load_filings(self, universe_df: pd.DataFrame) -> pd.DataFrame:
        # load 10-K data based on SEC universe

        logger.info("Fetching 10-K business descriptions...")

        loader = DataLoader(user_agent=self.user_agent)

        df = loader.run(universe_df)

        logger.info(f"Filings loaded: {len(df):,} companies")

        return df

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        # clean 10-K data, incl. business description (Item 1)

        logger.info("Cleaning business descriptions...")

        df_clean = self.cleaner.transform(df)

        logger.info(f"After cleaning: {len(df_clean):,} rows")

        return df_clean

    def embed(self, df: pd.DataFrame) -> pd.DataFrame:
        # generate embeddings using S-BERT based on 10-K company descriptions

        logger.info("Generating embeddings...")

        embeddings = self.embedder.run(
            df,
            output_path="data/embeddings/company_embeddings.parquet",
            reduce=True
        )

        logger.info("Embeddings generated")

        return embeddings

    def compute_similarity(self, embeddings_df: pd.DataFrame) -> pd.DataFrame:
        # compute company similarity based on the embeddings using cosine similarity

        logger.info("Computing cosine similarity matrix...")

        similarity = self.similarity.compute(embeddings_df)

        output_path = "data/processed/cosine_similarity_matrix.parquet"
        similarity.to_parquet(output_path)

        logger.info(f"Similarity matrix saved → {output_path}")

        return similarity

    def run(self) -> dict:
        """
        Executes full pipeline and returns artifacts.
        """

        # 1. universe
        universe = self.load_universe()

        # 2. filings
        raw_df = self.load_filings(universe)

        # 3. cleaning
        clean_df = self.clean(raw_df)

        # 4. embeddings
        embeddings_df = self.embed(clean_df)

        # 5. similarity
        similarity_df = self.compute_similarity(embeddings_df)

        return {
            "universe": universe,
            "raw": raw_df,
            "clean": clean_df,
            "embeddings": embeddings_df,
            "similarity": similarity_df
        }


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    runner = SECPipelineRunner(
        user_agent="your_email@example.com"
    )

    outputs = runner.run()

    print("\nPipeline complete.")
    print(f"Companies processed: {len(outputs['clean'])}")
    print(f"Embedding shape: {outputs['embeddings'].shape}")
    print(f"Similarity matrix shape: {outputs['similarity'].shape}")