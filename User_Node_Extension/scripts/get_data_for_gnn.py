import pandas as pd
import torch
from torch_geometric.data import Data
import logging
from pathlib import Path
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class GetDataForGNN:
    """Prepares a PyTorch Geometric Data object for graph neural network training.

    Loads user embeddings, edge lists, labels, train/val/test splits, and
    human-in-the-loop (HITL) annotations, then assembles them into a single
    ``torch_geometric.data.Data`` graph with node features, edge indices,
    edge weights, label tensors, and boolean masks for each split.

    Args:
        input_user_emb_file_name: Path to a Parquet file containing user
            embeddings. Must include a ``username_lower`` column,
            ``dim_*`` feature columns plus ``tweet_count``.
        input_edge_file_name: Path to a Parquet file containing edges with
            ``src``, ``dst``, and ``weight`` columns.
        input_labeled_users_file_name: Path to a CSV file with ``username``
            and ``consensus_label`` columns for LLM-labeled users.
        input_labeled_users_split_file_name: Path to a CSV file with
            ``username`` and ``label_type`` (train/val/test) columns.
        input_labeled_users_hitl_name: Path to a CSV file with ``username``
            and ``human_label`` columns for human-annotated overrides.
    """
    def __init__(
        self,
        input_user_emb_file_name,
        input_edge_file_name,
        input_labeled_users_file_name,
        input_labeled_users_split_file_name,
        input_labeled_users_hitl_name,
    ):

        self._input_user_emb_file_name = input_user_emb_file_name
        self._input_edge_file_name = input_edge_file_name
        self._input_labeled_user_file_name = input_labeled_users_file_name
        self._input_labeled_users_split_file_name = input_labeled_users_split_file_name
        self._input_labeled_users_hitl_name = input_labeled_users_hitl_name

        self._user_emb = None
        self._edges = None
        self._user2idx = None
        self._labeled_users = None
        self._label2idx = None
        self._split = None
        self._num_users = 0

    def _load_data(self) -> None:
        """
        Load all raw data files and build internal lookup mappings.
        Reads user embeddings, edges, labeled users, split assignments, and
        HITL annotations from disk. Also constructs ``_user2idx`` (username
        to node-index) and ``_label2idx`` (label string to integer) mappings.
        """
        logging.info("Start loading data")
        # Node features
        self._user_emb = pd.read_parquet(self._input_user_emb_file_name)
        logging.info(f"Number of users: {len(self._user_emb)}")

        # Edge list (undirected, with weights)
        self._edges = pd.read_parquet(self._input_edge_file_name)
        logging.info(f"Number of edges: {len(self._edges)}")

        # Create a mapping: username -> node index
        self._user2idx = {username: i for i, username in enumerate(self._user_emb['username_lower'])}
        self._num_users = len(self._user2idx)
        logging.info(f"Number of user nodes: {self._num_users}")

        # Labeled users
        self._labeled_users = pd.read_csv(self._input_labeled_user_file_name)
        logging.info(f"Number of labeled users: {len(self._labeled_users)}")

        # Create a mapping: label -> index
        unique_labels = sorted(self._labeled_users['consensus_label'].unique())
        self._label2idx = {label: idx for idx, label in enumerate(unique_labels)}
        logging.info(f"Number of label indices: {self._label2idx}")

        # Split list
        self._split = pd.read_csv(self._input_labeled_users_split_file_name)
        logging.info(f"Number of split users: {len(self._split)}")

        # human annotation results
        self._hitl = pd.read_csv(self._input_labeled_users_hitl_name)
        logging.info(f"Number of human labeled users: {len(self._hitl)}")

    def _get_x(self) -> torch.Tensor:
        """Build the node feature matrix.

        Extracts all ``dim_*`` columns and ``tweet_count`` from the user
        embedding dataframe, ordered consistently with ``_user2idx``.

        Returns:
            A float tensor of shape ``[num_nodes, num_features]``.
        """
        logging.info("Start getting x")
        # Extract features
        feature_cols = [c for c in self._user_emb.columns if c.startswith('dim_')] + ['tweet_count']

        # Map to node indices order
        ordered_users = list(self._user2idx.keys())
        user_emb = self._user_emb.set_index('username_lower').loc[ordered_users]
        x = torch.tensor(user_emb[feature_cols].values, dtype=torch.float)
        logging.info(f"x.shape: {x.shape}") # should be [num_nodes, 384+1]

        return x

    def _get_edge_index(self) -> torch.Tensor:
        """Build the edge index tensor for an undirected graph.

        Maps source and destination usernames to node indices, drops edges
        whose endpoints are missing, and creates both forward and reverse
        edges to represent an undirected graph.

        Returns:
            A long tensor of shape [2, 2 * num_valid_edges].
        """
        logging.info("Start getting edge_index")
        # Map src/dst usernames to node indices
        self._edges['src_idx'] = self._edges['src'].map(self._user2idx)
        self._edges['dst_idx'] = self._edges['dst'].map(self._user2idx)

        # Keep only valid mappings
        self._edges.dropna(subset=['src_idx', 'dst_idx'], inplace=True)
        self._edges.reset_index(drop=True, inplace=True)

        # Convert to integer tensor
        src = torch.tensor(self._edges['src_idx'].values, dtype=torch.long)
        dst = torch.tensor(self._edges['dst_idx'].values, dtype=torch.long)

        # Undirected: add both directions
        edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
        logging.info(f"edge_index.shape: {edge_index.shape}") # should be [2, 2*num_edges]
        return edge_index

    def _get_weight(self) -> torch.Tensor:
        """Build the edge weight tensor.

        Duplicates weights to match the doubled edge index (both directions).
        Must be called after ``_get_edge_index`` so that invalid edges have
        already been dropped from ``self._edges``.

        Returns:
            A float tensor of shape ``[2 * num_valid_edges]``.
        """
        logging.info("Start getting weight")
        weight = torch.tensor(self._edges['weight'].values, dtype=torch.float)
        # Duplicate for the second direction
        weight = torch.cat([weight, weight])
        logging.info(f"weight.shape: {weight.shape}") # should be the same as number of edge_index
        return weight

    def _get_y(self) -> torch.Tensor:
        """Build the node label tensor with HITL overrides.

        Initialises all labels to ``-1`` (unlabeled), fills in LLM consensus
        labels, then overrides with human-annotated labels where available.
        Logs agreement statistics between LLM and human annotations.

        Returns:
            A long tensor of shape [num_nodes] where each entry is a
            label index or ``-1`` for unlabeled nodes.
        """
        logging.info("Start getting y")

        # Initialize y with -1 (unlabeled)
        y = torch.full((self._num_users,), -1, dtype=torch.long)

        # Fill in labels for labeled users
        self._labeled_users['node_idx'] = self._labeled_users['username'].map(self._user2idx)
        self._labeled_users.dropna(subset=['node_idx'], inplace=True)
        self._labeled_users['node_idx'] = self._labeled_users['node_idx'].astype(int)
        self._labeled_users['label_idx'] = self._labeled_users['consensus_label'].map(self._label2idx)

        for _, row in self._labeled_users.iterrows():
            y[row['node_idx']] = row['label_idx']

        num_labeled = (y >= 0).sum().item()
        logging.info(f"Labeled nodes: {num_labeled} / {self._num_users}")

        # Added: Override with human-annotated labels (HITL)
        # self._hitl['human_label'] = self._hitl['human_label'].replace('others', 'other')
        self._hitl['node_idx'] = self._hitl['username'].map(self._user2idx)
        self._hitl.dropna(subset=['node_idx'], inplace=True)
        self._hitl['node_idx'] = self._hitl['node_idx'].astype(int)
        self._hitl['label_idx'] = self._hitl['human_label'].map(self._label2idx)
        self._hitl.dropna(subset=['label_idx'], inplace=True)
        self._hitl['label_idx'] = self._hitl['label_idx'].astype(int)

        override_count = 0
        agreement_count = 0
        
        for _, row in self._hitl.iterrows():
            node_idx = row['node_idx']
            human_label = row['label_idx']
            llm_label = y[node_idx]
            
            if llm_label != human_label:
                override_count += 1
            else:
                agreement_count += 1
            
            y[node_idx] = human_label

        total_labeled = (y >= 0).sum().item()
        logging.info(f"Human-labeled (HITL) nodes: {len(self._hitl)}")
        logging.info(f"  - Overridden (disagreement): {override_count}")
        logging.info(f"  - Agreed with LLM: {agreement_count}")
        logging.info(f"  - Agreement rate: {agreement_count / len(self._hitl) * 100:.2f}%")
        logging.info(f"Total labeled nodes: {total_labeled} / {self._num_users}")

        # [MODIFICATION END]

        return y

    def _add_masks(self, gnn_data: Data) -> Data:
        """Attach train, validation, and test boolean masks to the graph.

        Reads the split CSV to assign each labeled user to exactly one of
        train, val, or test. Runs a series of sanity checks to ensure masks
        are mutually exclusive and cover all (and only) labeled nodes.

        Args:
            gnn_data: A ``Data`` object that already has ``y`` set.

        Returns:
            The same ``Data`` object with ``train_mask``, ``val_mask``, and
            ``test_mask`` boolean tensors attached.

        Raises:
            AssertionError: If masks overlap, have the wrong shape/dtype, or
                do not align exactly with the set of labeled nodes.
        """
        logging.info("Start getting masks")

        # Initialize masks
        train_mask = torch.zeros(self._num_users, dtype=torch.bool)
        val_mask = torch.zeros(self._num_users, dtype=torch.bool)
        test_mask = torch.zeros(self._num_users, dtype=torch.bool)

        # Map usernames to node indices
        self._split['node_idx'] = self._split['username'].map(self._user2idx)
        self._split.dropna(subset=['node_idx'], inplace=True)
        self._split['node_idx'] = self._split['node_idx'].astype(int)

        # Fill masks
        for _, row in self._split.iterrows():
            if row['label_type'] == 'train':
                train_mask[row['node_idx']] = True
            elif row['label_type'] == 'val':
                val_mask[row['node_idx']] = True
            elif row['label_type'] == 'test':
                test_mask[row['node_idx']] = True

        # Attach to Data object
        gnn_data.train_mask = train_mask
        gnn_data.val_mask = val_mask
        gnn_data.test_mask = test_mask

        # --- Sanity checks ---
        assert gnn_data.train_mask.shape[0] == self._num_users
        assert gnn_data.val_mask.shape[0] == self._num_users
        assert gnn_data.test_mask.shape[0] == self._num_users

        assert gnn_data.train_mask.dtype == torch.bool
        assert gnn_data.val_mask.dtype == torch.bool
        assert gnn_data.test_mask.dtype == torch.bool

        assert not (gnn_data.train_mask & gnn_data.val_mask).any()
        assert not (gnn_data.train_mask & gnn_data.test_mask).any()
        assert not (gnn_data.val_mask & gnn_data.test_mask).any()

        labeled_mask = gnn_data.y >= 0

        assert not (gnn_data.train_mask & ~labeled_mask).any()
        assert not (gnn_data.val_mask & ~labeled_mask).any()
        assert not (gnn_data.test_mask & ~labeled_mask).any()

        masked_labeled = (
                gnn_data.train_mask |
                gnn_data.val_mask |
                gnn_data.test_mask
        )

        assert torch.equal(masked_labeled, labeled_mask)

        logging.info(
            f"Split sizes — "
            f"train: {gnn_data.train_mask.sum().item()}, "
            f"val: {gnn_data.val_mask.sum().item()}, "
            f"test: {gnn_data.test_mask.sum().item()}"
        )

        return gnn_data


    def get_data(self) -> Data:
        """Load all inputs and assemble the full PyTorch Geometric graph.

        Orchestrates the pipeline: load raw files, build node features,
        edge index, edge weights, labels (with HITL overrides), and
        train/val/test masks.

        Returns:
            A ``torch_geometric.data.Data`` object containing ``x``,
            ``edge_index``, ``edge_attr``, ``y``, ``label_mapping``,
            ``node_ids``, ``train_mask``, ``val_mask``, and ``test_mask``.
        """
        self._load_data()
        logging.info("Start getting data")
        x = self._get_x()
        edge_index = self._get_edge_index()
        weight = self._get_weight()
        y = self._get_y()
        usernames = self._user_emb['username_lower'].values

        gnn_data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=weight,
            y=y,
            label_mapping=self._label2idx,
            node_ids=usernames,  # Keep username mapping for later
        )

        gnn_data = self._add_masks(gnn_data)
        return gnn_data

    def save_data(self, gnn_data: Data, data_path: Path) -> None:
        """Persist the graph and split metadata to disk.

        Saves the full ``Data`` object as a ``.pt`` file and writes a JSON
        file with split indices and summary statistics.

        Args:
            gnn_data: The assembled graph data object.
            data_path: Directory where output files will be written.

        Note:
            Creates two files: ``graph_data_with_masks.pt`` (the serialised
            graph) and ``split_indices.json`` (split indices and metadata).
        """
        # Save complete graph with masks
        output_path = data_path / "graph_data_with_masks.pt"
        torch.save(data, output_path)

        # Save split indices for reference
        split_info = {
            'train_indices': torch.where(data.train_mask)[0].tolist(),
            'val_indices': torch.where(data.val_mask)[0].tolist(),
            'test_indices': torch.where(data.test_mask)[0].tolist(),
            'label_mapping': data.label_mapping,
            # 'idx_to_label': data.idx_to_label,
            'total_nodes': data.num_nodes,
            'total_edges': data.num_edges,
            'num_features': data.num_features,
            'num_classes': len(data.label_mapping),
        }
        
        import json
        split_info_path = data_path / 'split_indices.json'
        with open(split_info_path, 'w') as f:
            json.dump(split_info, f, indent=2)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    gd = GetDataForGNN(
        input_user_emb_file_name="./data/user_embedding.parquet",
        input_edge_file_name="./data/edges.parquet",
        input_labeled_users_file_name="./data/labeled_users_consensus.csv",
        input_labeled_users_split_file_name="./data/labeled_users_split.csv",
        input_labeled_users_hitl_name="./data/labeled_users_hitl.csv"
    )
    data = gd.get_data()
    gd.save_data(data, Path("./data"))
