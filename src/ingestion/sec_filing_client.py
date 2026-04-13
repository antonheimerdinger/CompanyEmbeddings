import pandas as pd
from typing import Optional, Dict, List
from tqdm import tqdm

from edgar import Company, set_identity


class SECFilingClient:
    """
    Uses edgartools to fetch latest 10-K business descriptions for a full company universe.
    """

    def __init__(self, user_agent: str):
        # REQUIRED by SEC when using edgar tools
        set_identity(user_agent)

    @staticmethod
    def get_company(cik: int) -> Company:
        # get company object
        return Company(cik)

    @staticmethod
    def get_latest_10k(company: Company):
        # get latest 10-K object
        return company.get_filings(form="10-K")[0].obj()

    @staticmethod
    def extract_business(ten_k) -> Optional[str]:
        # extract business description section
        return ten_k.business

    def process_company(self, cik: int) -> Optional[Dict]:
        # process one company based on cik
        company = self.get_company(cik)
        latest_10k = self.get_latest_10k(company)
        business_text = self.extract_business(latest_10k)

        return {
            "cik": cik,
            "company_name": getattr(company, "name", None),
            "ticker": getattr(company, "ticker", None),
            "filing_date": getattr(latest_10k, "filing_date", None),
            "accession_number": getattr(latest_10k, "accession_number", None),
            "business_description": business_text,
        }

    def build_dataset(
        self,
        universe_df: pd.DataFrame,
    ) -> pd.DataFrame:
        # function to retrieve all company infos for universe of CIKs

        results: List[Dict] = []

        df = universe_df.copy()

        for i, row in tqdm(df.iterrows(), total=len(df), desc="Processing companies"):

            cik = int(row["cik"])

            try:
                result = self.process_company(cik)
            except Exception as e:
                continue

            if result:
                results.append(result)

        return pd.DataFrame(results)
