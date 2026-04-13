import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from sklearn.manifold import TSNE


class Embedder:
    """
    SBERT-style embedder for SEC business descriptions.
    """

    def __init__(
        self,
        model_ckpt: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 128,
        device: str = None
    ):
        self.model_ckpt = model_ckpt
        self.batch_size = batch_size

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = None
        self.model = None

    def load_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_ckpt)
        self.model = AutoModel.from_pretrained(self.model_ckpt, ignore_mismatched_sizes=True)

        self.model.to(self.device)
        self.model.eval()

        return self.tokenizer, self.model

    @staticmethod
    def mean_pooling(model_output, attention_mask):
        token_embeddings = model_output.last_hidden_state

        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()

        summed = torch.sum(token_embeddings * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)

        return summed / counts

    def encode(self, df: pd.DataFrame, text_col: str = "business_description") -> np.ndarray:
        """
        Returns L2-normalized embeddings for input dataframe.
        """

        if self.tokenizer is None or self.model is None:
            self.load_model()

        texts = df[text_col].fillna("").astype(str).tolist()

        all_embeddings = []

        for i in tqdm(range(0, len(texts), self.batch_size), desc="Embedding SEC filings"):
            batch_texts = texts[i:i + self.batch_size]

            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                return_tensors="pt"
            )

            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            with torch.no_grad():
                model_output = self.model(**encoded)

            embeddings = self.mean_pooling(model_output, encoded["attention_mask"])

            embeddings = F.normalize(embeddings, p=2, dim=1)

            all_embeddings.append(embeddings.cpu())

        return torch.cat(all_embeddings, dim=0).numpy()

    def reduce_tsne(
        self,
        embeddings: np.ndarray,
        perplexity: int = 30,
        random_state: int = 42
    ) -> pd.DataFrame:
        """
        Reduce embeddings using TSNE to 2D for visualization.
        """

        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            learning_rate="auto",
            init="pca",
            random_state=random_state
        )

        reduced = tsne.fit_transform(embeddings)

        return pd.DataFrame(reduced, columns=["x", "y"])

    def run(
        self,
        df: pd.DataFrame,
        output_path: str = "data/embeddings/company_embeddings.parquet",
        reduce: bool = False
    ) -> pd.DataFrame:
        """
        End-to-end embedding pipeline.
        """

        embeddings = self.encode(df)

        output_df = pd.DataFrame(
            embeddings,
            index=df["cik"].values
        )

        output_df.index.name = "cik"

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        output_df.to_parquet(output_path)

        if reduce:
            reduced_df = self.reduce_tsne(embeddings)
            reduced_df["cik"] = df["cik"].values
            reduced_df.to_parquet(output_path.replace(".parquet", "_2d.parquet"))

        return output_df
