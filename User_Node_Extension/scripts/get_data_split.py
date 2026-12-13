import pandas as pd
import logging
import time

from sklearn.model_selection import train_test_split


class GetDataSplit():
    """Split a labeled-users CSV into stratified train/val/test sets.

    Reads a CSV of usernames and consensus labels, performs a two-stage
    stratified split (first train vs. temp, then temp into val and test),
    tags each row with its ``label_type``, and writes the combined result
    back to a single CSV.

    Args:
        input_file_name: Name of the input CSV file.
            Must contain at least ``username`` and ``consensus_label`` columns.
        output_file_name: Name of the output CSV file.
    """

    def __init__(self, input_file_name, output_file_name) -> None:
        self._input_file_name = input_file_name
        self._output_file_name = output_file_name

        self._data = None
        self._username_col = 'username'
        self._label_col = 'consensus_label'

        self._train_ratio = 0.70
        self._val_ratio = 0.15
        self._test_ratio = 0.15

        self._seed = 42

    def _get_train_val_test_data(self):
        """Perform a stratified two-stage split into train, val, and test sets.

        The first split separates training data from a temporary holdout
        using the configured train ratio.
        The second split divides the holdout into validation and test
        sets according to the val/test ratio.
        Both splits are stratified on ``consensus_label`` to preserve
        class distribution. Each resulting dataframe is tagged with a
        ``label_type`` column (``train``, ``val``, or ``test``).

        Returns:
           A tuple ``(train_df, val_df, test_df)`` of pandas DataFrames.
        """
        train_df, temp_test_df = train_test_split(
            self._data,
            test_size=(self._val_ratio + self._test_ratio),
            random_state=self._seed,
            stratify=self._data[self._label_col]
        )

        val_size = self._val_ratio / (self._val_ratio + self._test_ratio)
        val_df, test_df = train_test_split(
            temp_test_df,
            test_size=(1 - val_size),
            random_state=self._seed,
            stratify=temp_test_df[self._label_col]
        )

        logging.info(f"Split sizes - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

        # add label type
        train_df["label_type"] = "train"
        val_df["label_type"] = "val"
        test_df["label_type"] = "test"

        return train_df, val_df, test_df

    def run(self)->None:
        """Execute the full split pipeline: load, split, combine, and export.

        Reads the input CSV, splits it into train/val/test via
        ``_get_train_val_test_data``, concatenates the three dataframes,
        and writes the result to the output CSV.
        """
        logging.info(f"Running GetDataSplit")

        # Load Data
        logging.info(f"Start loading data: {self._input_file_name}")
        self._data = pd.read_csv(
            f"{self._input_file_name}",
            usecols=[self._username_col, self._label_col],
            dtype={self._username_col: "string", self._label_col: "string"}
        )
        logging.info(f"Row count: {len(self._data)}")

        # Split into train/val/test
        logging.info(f"Start splitting data")
        train_df, val_df, test_df = self._get_train_val_test_data()

        # Aggregate the split data again
        logging.info(f"Start combing split data")
        df_combined = pd.concat([train_df, val_df, test_df], axis=0)
        logging.info(f"Combined data count: {len(df_combined)}")

        # Export data
        df_combined.to_csv(self._output_file_name, index=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    gds = GetDataSplit(
       input_file_name="./data/labeled_users.csv",
       output_file_name="./data/labeled_users_split.csv",
    )
    gds.run()








