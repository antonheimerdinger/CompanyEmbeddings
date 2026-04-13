import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class SimilarityCalculator:
    """
    Computes cosine similarity between embedding vectors.
    """

    def _full_cosine(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Fully vectorized cosine similarity.
        """

        return cosine_similarity(embeddings)

    def compute(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Input:
            DataFrame where rows are entities and columns are embedding dims

        Output:
            DataFrame (NxN cosine similarity matrix)
        """

        embeddings = data.to_numpy(dtype=np.float32)

        similarity_matrix = self._full_cosine(embeddings)

        return pd.DataFrame(
            similarity_matrix,
            index=data.index,
            columns=data.index
        )
