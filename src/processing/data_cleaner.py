import re
import pandas as pd
from typing import Optional


class SECBusinessTextCleaner:
    """
    Cleans SEC 10-K business descriptions for NLP.
    """

    def __init__(
        self,
        min_length: int = 200,
        max_length: int = 20000
    ):
        self.min_length = min_length
        self.max_length = max_length

    def clean_text(self, text: Optional[str]) -> Optional[str]:
        if not text or not isinstance(text, str):
            return None

        # Remove HTML remnants
        text = re.sub(r"<[^>]+>", " ", text)

        # Remove excessive whitespace
        text = re.sub(r"\s+", " ", text)

        # Remove weird unicode artifacts
        text = text.encode("utf-8", "ignore").decode("utf-8")

        # Remove SEC boilerplate artifacts
        text = re.sub(r"Item\s+\d+[A-Z]?\.", " ", text, flags=re.IGNORECASE)

        # Remove multiple dots / separators
        text = re.sub(r"\.{2,}", ".", text)

        text = text[:1000]

        return text.strip()

    def is_valid(self, text) -> bool:
        if not isinstance(text, str):
            return False

        length = len(text)
        return self.min_length <= length <= self.max_length

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies cleaning pipeline to SEC dataset.
        Expected column: business_description
        """

        df = df.copy()

        # clean text
        df["business_description_clean"] = df["business_description"].apply(
            self.clean_text
        )

        # filter invalid rows
        df = df[df["business_description_clean"].apply(self.is_valid)]

        # drop raw text
        df = df.drop(columns=["business_description"])

        # rename clean column to canonical name
        df = df.rename(columns={
            "business_description_clean": "business_description"
        })

        return df

    def transform_text(self, text: str) -> Optional[str]:
        cleaned = self.clean_text(text)

        if self.is_valid(cleaned):
            return cleaned

        return None