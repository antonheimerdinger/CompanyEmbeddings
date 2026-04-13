import pandas as pd
from pathlib import Path
from tqdm import tqdm
import time
import logging

from src.ingestion.sec_filing_client import SECFilingClient

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Orchestrates full ingestion:
    - takes ticker universe
    - fetches latest 10-K business descriptions
    - persists results incrementally
    """

    def __init__(
        self,
        user_agent: str,
        output_path: str = "data/interim/sec_business_dataset.parquet",
    ):
        self.client = SECFilingClient(user_agent=user_agent)
        self.output_path = Path(output_path)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def _save_final(self, df: pd.DataFrame):
        df.to_parquet(self.output_path, index=False)

    def run(self, universe_df: pd.DataFrame) -> pd.DataFrame:
        """
        Build full SEC 10-K business description dataset.
        """

        universe_df = universe_df.copy()
        final_df = self.client.build_dataset(universe_df)
        self._save_final(final_df)

        return final_df