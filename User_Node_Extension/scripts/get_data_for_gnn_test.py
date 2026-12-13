import unittest
import logging
import torch
from torch_geometric.data import Data
from master.User_Node_Extension.scripts.get_data_for_gnn import GetDataForGNN

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


class TestGetDataForGNN(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        logger.info("Initializing GetDataForGNN instance and generating Data...")

        cls.gd = GetDataForGNN(
            input_user_emb_file_name="./data/user_embedding_with_description.parquet",
            input_edge_file_name="./data/edges.parquet",
            input_labeled_users_file_name="./data/labeled_users_consensus.csv",
            input_labeled_users_split_file_name="./data/labeled_users_split.csv",
        )

        cls.data: Data = cls.gd.get_data()

        logger.info("Data object successfully created.")

    def test_data_exists(self):
        logger.info("Testing if Data object is correctly instantiated...")
        self.assertIsInstance(self.data, Data)
        logger.info("✔ Data object is valid.")

    def test_x_shape(self):
        logger.info("Testing x tensor shape...")
        x = self.data.x
        self.assertIsInstance(x, torch.Tensor)
        self.assertEqual(x.dim(), 2)
        logger.info(f"✔ x has shape {x.shape}")  # torch.Size([212697, 385])

    def test_edge_index(self):
        logger.info("Testing edge_index tensor validity...")
        edge_index = self.data.edge_index
        self.assertEqual(edge_index.dim(), 2)
        self.assertEqual(edge_index.size(0), 2)
        logger.info(f"✔ edge_index shape is {edge_index.shape}")  # torch.Size([2, 5394766])

        max_index = torch.max(edge_index).item()
        self.assertLess(max_index, self.data.x.size(0))
        logger.info("✔ All edge indices are within valid range.")

    def test_edge_weights(self):
        logger.info("Testing edge_attr / weight tensor...")
        w = self.data.edge_attr

        num_edges = self.data.edge_index.size(1)
        self.assertEqual(w.size(0), num_edges)

        logger.info(f"✔ edge_attr length matches edges ({w.size(0)}).")  # torch.Size([5394766])

    def test_label_mapping(self):
        logger.info("Testing label_mapping existence...")
        self.assertIsInstance(self.data.label_mapping, dict)
        logger.info(f"✔ label_mapping found: {self.data.label_mapping}")  # {'activist': 0, 'citizen': 1, 'journalist': 2, 'ngo': 3, 'organization': 4, 'other': 5, 'politician': 6, 'scientist/academic': 7}

    def test_y_labels(self):
        logger.info("Testing label vector y...")
        y = self.data.y
        self.assertEqual(y.size(0), self.data.x.size(0))
        logger.info("✔ y length matches number of nodes.")  # 21057

        labeled_count = int((y >= 0).sum())
        logger.info(f"Number of labeled nodes: {labeled_count}")
        self.assertGreater(labeled_count, 0, "No labeled nodes found!")

    def check_user_node_idx(self, target_username, node_idx, correct_idx):
        logger.info(f"Checking existence of {target_username}")
        self.assertEqual(node_idx, correct_idx)
        logger.info(f"✔ Node index for {target_username}: {node_idx}")

    def check_x_vector(self, target_username, node_idx, correct_tweet_count):
        logger.info(f"Checking x vector for {target_username}")
        x_vec = self.data.x[node_idx]

        # Shape & dtype
        self.assertEqual(x_vec.dim(), 1)
        self.assertEqual(x_vec.size(0), self.data.x.size(1))
        self.assertTrue(torch.isfinite(x_vec).all())

        # tweet_count sanity (last dimension)
        self.assertEqual(x_vec[-1].item(), correct_tweet_count)

        logger.info(f"✔ x vector for {target_username} verified")

    def check_y_label(self, target_username, node_idx, correct_label_idx):
        logger.info(f"Checking y label for {target_username}")
        y_val = self.data.y[node_idx].item()
        self.assertEqual(y_val, correct_label_idx)
        logger.info(f"✔ Label y for {target_username}: {y_val}")

    def check_edges(self, target_username, user2idx, node_idx, correct_edge_count):
        logger.info(f"Checking edges for {target_username}")
        edge_index = self.data.edge_index
        src, dst = edge_index
        mask = (src == node_idx) | (dst == node_idx)

        connected_src = src[mask]
        connected_dst = dst[mask]
        connected_weights = self.data.edge_attr[mask]

        # Build reverse mapping
        idx2user = {v: k for k, v in user2idx.items()}

        # ----- Print edges with usernames -----
        logger.info(
            f"Edges involving {target_username} (total {connected_src.size(0)} edges):"
        )

        for s, d, w in zip(connected_src, connected_dst, connected_weights):
            s, d = s.item(), d.item()
            logger.info(
                f"  {idx2user[s]} (idx={s}) --> {idx2user[d]} (idx={d})     weight={w.item()}"
            )

        self.assertEqual(connected_src.size(0), correct_edge_count)

        # Node must have edges
        self.assertGreater(
            connected_src.size(0), 0,
            "User has no connected edges!"
        )

        # Edge count consistency
        self.assertEqual(
            connected_src.size(0),
            connected_dst.size(0)
        )
        self.assertEqual(
            connected_src.size(0),
            connected_weights.size(0)
        )

        # All weights positive
        self.assertTrue((connected_weights > 0).all())

        # Undirected consistency check
        for s, d in zip(connected_src, connected_dst):
            s, d = s.item(), d.item()
            reverse_exists = (
                    (src == d) & (dst == s)
            ).any()
            self.assertTrue(
                reverse_exists,
                f"Missing reverse edge for ({s} -> {d})"
            )

        # Ensure node has edges
        self.assertGreater(
            connected_src.size(0), 0,
            "User has no connected edges!"
        )

    def test_specific_user_values(self):
        """Inspect x, edges, weights, and y for a specific username."""
        user2idx = self.gd._user2idx

        # user 1: thereselysaught (no label)
        target_username = "thereselysaught"
        logger.info(f"Testing specific user: {target_username}")
        self.assertIn(target_username, user2idx)
        node_idx = user2idx[target_username]

        # ----- Check user node idx
        self.check_user_node_idx(target_username, node_idx, correct_idx=189542)

        # ----- x vector -----
        self.check_x_vector(target_username, node_idx, correct_tweet_count=4.0)

        # ----- y label -----
        self.check_y_label(target_username, node_idx, correct_label_idx=-1)

        # ----- Masks sanity  -----
        self.assertFalse(self.data.train_mask[node_idx])
        self.assertFalse(self.data.val_mask[node_idx])
        self.assertFalse(self.data.test_mask[node_idx])

        # ----- Edges -----
        self.check_edges(target_username, user2idx, node_idx, correct_edge_count=20)

        """
         Edges involving thereselysaught (total 20 edges):
            anniemaek (idx=12983) --> thereselysaught (idx=189542)     weight=4.0
            curmudgeon1836 (idx=45125) --> thereselysaught (idx=189542)     weight=4.0
            dbrendanjohnson (idx=48894) --> thereselysaught (idx=189542)     weight=2.0
            laurie_l_l (idx=110144) --> thereselysaught (idx=189542)     weight=3.0
            lukoyeatwoli (idx=116045) --> thereselysaught (idx=189542)     weight=4.0
            seyeabimbola (idx=171507) --> thereselysaught (idx=189542)     weight=4.0
            socmedmjw (idx=176434) --> thereselysaught (idx=189542)     weight=4.0
            socmedonair (idx=176435) --> thereselysaught (idx=189542)     weight=4.0
            thereselysaught (idx=189542) --> unsymbolize (idx=198956)     weight=4.0
            thereselysaught (idx=189542) --> wcdrs4ph (idx=204890)     weight=4.0
            thereselysaught (idx=189542) --> anniemaek (idx=12983)     weight=4.0
            thereselysaught (idx=189542) --> curmudgeon1836 (idx=45125)     weight=4.0
            thereselysaught (idx=189542) --> dbrendanjohnson (idx=48894)     weight=2.0
            thereselysaught (idx=189542) --> laurie_l_l (idx=110144)     weight=3.0
            thereselysaught (idx=189542) --> lukoyeatwoli (idx=116045)     weight=4.0
            thereselysaught (idx=189542) --> seyeabimbola (idx=171507)     weight=4.0
            thereselysaught (idx=189542) --> socmedmjw (idx=176434)     weight=4.0
            thereselysaught (idx=189542) --> socmedonair (idx=176435)     weight=4.0
            unsymbolize (idx=198956) --> thereselysaught (idx=189542)     weight=4.0
            wcdrs4ph (idx=204890) --> thereselysaught (idx=189542)     weight=4.0
        """

        # user 2: carlawalworth (train, citizen)
        target_username = "carlawalworth"
        logger.info(f"Testing specific user: {target_username}")
        self.assertIn(target_username, user2idx)
        node_idx = user2idx[target_username]

        # ----- x vector -----
        self.check_x_vector(target_username, node_idx, correct_tweet_count=4.0)

        # ----- y label -----
        self.check_y_label(target_username, node_idx, correct_label_idx=1)

        # ----- Masks sanity  -----
        self.assertTrue(self.data.train_mask[node_idx])
        self.assertFalse(self.data.val_mask[node_idx])
        self.assertFalse(self.data.test_mask[node_idx])

        # user 3: nsplibrary (val, organization)
        target_username = "nsplibrary"
        logger.info(f"Testing specific user: {target_username}")
        self.assertIn(target_username, user2idx)
        node_idx = user2idx[target_username]

        # ----- x vector -----
        self.check_x_vector(target_username, node_idx, correct_tweet_count=5.0)

        # ----- y label -----
        self.check_y_label(target_username, node_idx, correct_label_idx=4)

        # ----- Masks sanity  -----
        self.assertFalse(self.data.train_mask[node_idx])
        self.assertTrue(self.data.val_mask[node_idx])
        self.assertFalse(self.data.test_mask[node_idx])

        # user 4: cardiffcurator (test, scientist)
        target_username = "cardiffcurator"
        logger.info(f"Testing specific user: {target_username}")
        self.assertIn(target_username, user2idx)
        node_idx = user2idx[target_username]

        # ----- x vector -----
        self.check_x_vector(target_username, node_idx, correct_tweet_count=22.0)

        # ----- y label -----
        self.check_y_label(target_username, node_idx, correct_label_idx=7)

        # ----- Masks sanity  -----
        self.assertFalse(self.data.train_mask[node_idx])
        self.assertFalse(self.data.val_mask[node_idx])
        self.assertTrue(self.data.test_mask[node_idx])

        logger.info("✔ Specific-user test completed successfully.")


if __name__ == "__main__":
    unittest.main()
