import requests
import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

SEC_TICKER_URL = "https://www.sec.gov/files/company_tickers_exchange.json"


class SECTickerUniverse:
    """
    One-time pull of full SEC ticker universe snapshot.
    """

    def __init__(self, user_agent: str = "email@example.com)"):
        self.headers = {
            "User-Agent": user_agent,
        }

    def fetch(self) -> dict:
        """
        Single call to retrieve full SEC universe snapshot.
        """

        logger.info("Fetching SEC full ticker universe (one-time snapshot)...")

        resp = requests.get(SEC_TICKER_URL, headers=self.headers, timeout=30)
        resp.raise_for_status()

        return resp.json()

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert SEC snapshot JSON into a normalized DataFrame.
        """

        data = self.fetch()

        fields = data["fields"]
        rows = data["data"]

        df = pd.DataFrame(rows, columns=fields)

        df["cik"] = df["cik"].astype(int)
        df["ticker"] = df["ticker"].astype(str).str.upper()
        df["name"] = df["name"].astype(str)
        df["exchange"] = df["exchange"].astype(str)

        # Clean duplicates
        df = df.drop_duplicates(subset=["cik"])
        df = df.reset_index(drop=True)

        logger.info(f"Loaded SEC universe: {len(df):,} listings")

        return df

    def save_local(self, path: str = "data/raw/sec_company_tickers.parquet"):
        """
        Save data.
        """

        df = self.to_dataframe()

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        df.to_parquet(path, index=False)

        return path
