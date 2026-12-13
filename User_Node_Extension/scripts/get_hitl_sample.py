import pandas as pd
import logging
import time

from sklearn.model_selection import train_test_split


class GetHITLSample:
    """Sample test-set users for human-in-the-loop (HITL) annotation.

    Joins an agreement-analysis CSV with a user-split CSV, filters to the
    test set, draws a random sample, splits it into two equal halves (for
    distribution to separate annotators), and exports both halves as
    sheets in a single Excel workbook.

    Args:
        input_agreement_file_name: Name of the agreement-analysis CSV.
            Must contain ``username``, ``description``, ``tweet_t_texts``,
            ``reply_texts``, and ``tweet_m_texts`` columns.
        input_user_split_file_name: Name of the user-split CSV. Must
            contain ``username``, ``label_type``, and ``consensus_label`` columns.
        output_file_name: Name for the output Excel file.
        n_sample: Number of test-set users to sample. Defaults to 800.
    """
    def __init__(self,
                 input_agreement_file_name,
                 input_user_split_file_name,
                 output_file_name,
                 n_sample=800):
        self._input_agreement_file_name = input_agreement_file_name
        self._input_user_split_file_name = input_user_split_file_name
        self._output_file_name = output_file_name
        self._data = None
        self._n_sample = n_sample
        self._random_state = 42

    def _get_data(self) -> None:
        """Load and merge input files, keeping only test-set users.

        Reads the agreement-analysis and user-split CSVs, inner-joins them
        on ``username``, filters to rows where ``label_type == 'test'``,
        and drops the ``label_type`` and ``consensus_label`` columns so
        that annotators review users without seeing existing labels.
        """
        agreement_df = pd.read_csv(
            f"{self._input_agreement_file_name}",
            usecols=["username", "description", "tweet_t_texts", "reply_texts", "tweet_m_texts"],
            dtype={"username": "string", "description": "string", "tweet_t_texts": "string", "reply_texts": "string", "tweet_m_texts": "string"},
        )
        user_split_df = pd.read_csv(f"{self._input_user_split_file_name}")
        agreement_with_label_df = agreement_df.merge(user_split_df, how="inner", on="username")
        self._data = agreement_with_label_df[agreement_with_label_df['label_type'] == 'test'].drop(columns=['label_type', 'consensus_label'])
        logging.info(f"Test set count: {len(self._data)}")

    def run(self) -> None:
        """Execute the full HITL sampling pipeline.

        Steps:
            1. Load and merge input data via ``_get_data``.
            2. Draw ``n_sample`` random users from the test set.
            3. Split the sample into two equal halves for independent
               annotation.
            4. Export both halves as separate sheets (``split1``, ``split2``)
               in a single ``.xlsx`` workbook.
        """
        to = time.time()
        logging.info(f"Running GetHITLSample")
        # Load data
        logging.info(f"Start loading data: {self._input_agreement_file_name}, {self._input_user_split_file_name}")
        self._get_data()
        # Sample n items
        logging.info(f"Start getting {self._n_sample} samples")
        random_sample = self._data.sample(n=self._n_sample, random_state=self._random_state)
        logging.info(f"Sample count: {len(random_sample)}")
        # Split into half
        split1, split2 = train_test_split(
            random_sample,
            test_size=0.5,
            random_state=42,
        )
        logging.info(f"Sample count: split1: {len(split1)}, split2: {len(split2)}")
        logging.info(f"Start exporting data: {self._output_file_name}")
        with pd.ExcelWriter(self._output_file_name) as writer:
            split1.to_excel(writer, sheet_name='split1', index=False)
            split2.to_excel(writer, sheet_name='split2', index=False)
        logging.info(f"Finish exporting data: {self._output_file_name} after {time.time() - to} seconds")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ghs = GetHITLSample(
        input_agreement_file_name="./data/agreement_analysis.csv",
        input_user_split_file_name="./data/labeled_users_split.csv",
        output_file_name="./data/hitl_sample.xlsx",
    )
    ghs.run()
