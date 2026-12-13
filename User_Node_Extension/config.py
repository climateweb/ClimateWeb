from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Any, Optional

from dotenv import load_dotenv
from openai import OpenAI
from transformers import BitsAndBytesConfig
import torch

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
# CHECKPOINT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"

for directory in (DATA_DIR, LOG_DIR):
    directory.mkdir(parents=True, exist_ok=True)

@dataclass
class Neo4jConfig:
    uri: str = os.getenv("NEO4J_URI")
    user: str = os.getenv("NEO4J_USER")
    password: str = os.getenv("NEO4J_PASSWORD")
    database: str = os.getenv("NEO4J_DATABASE")
    fetch_batch_size: int = 1000

@dataclass
class EmbeddingConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    text_properties: List[str] = field(
        default_factory=lambda: ["user.profile", "user.behavior"]
    )
    write_property: str = "embedding"
    device: str = "cpu"

@dataclass
class LLMConfig:
    """
    Configuration for a Language Model, supporting API providers (OpenAI, Groq, HF)
    and local HuggingFace models.
    """
    
    # 'provider' options: 'openai', 'groq', 'huggingface', 'local'
    provider: str
    
    # 'model_id' is the API model name or HF hub identifier
    model_id: str
    
    # API key (optional for local models)
    api_key: Optional[str] = None

    client: Optional[OpenAI] = None
    
    # Generation parameters
    temperature: float = 0.0
    max_tokens: int = 128
    
    # Local model specific parameters
    # Use this to pass args like device_map, quantization, etc.
    model_kwargs: Dict[str, Any] = field(default_factory=dict)
    
    # Pipeline parameters
    label_property: str = "llm_label"
    # zero-shot classification prompt template
    
    # # improved:
    # prompt_template: str = (
    #     "You are an expert social scientist specializing in social media discourse analysis and actor classification."
    #     "Your task is to classify a Twitter user into ONE of the following 8 categories based on their profile and recent activity:\n\n"
    #     "Pre-defined labels including: {labels}\n"
    #     "Label definitions:\n"

    #     "'activist': An individual primarily focused on advocating for a specific social, political,or environmental causeTheir content is consistently pushed towardsraising aawareness or demanding changeOtherwizeitsacitizen whenithasno other profession roleSome corner cases:\n"
    #         "- If a user only tweet about climate change event and very few (less than 20%） about their personal life it is functioning as an Activist.\n"
    #         "- Activists recruit. If they are posting links to fundraisers, rallies, or coordinated email campaigns they are Activists.\n"
    #         "- If a user protests for other social topics, it still falls as an Activists.\n\n"
    
    #     "'citizen': A general member of the public. Their account is personal sharing mixed content about daily Life hobbies, or random thoughts. They do not represent an institution or a specific professionaL agenda in their bio Some corner cases:"
    #         "- If a user who is currently furious about a specific news event and tweeting about it occationally but normally tweets about personal life and thought that not related to climat change it is a Citizen\n\n"
        
    #     "'organization': A for-profit corporation, businessgovernment agency（institutional account）,college/university accournt or brand Note: This excludes NGOs and Media companies as our journalist covers media entitiesn\n\n"
        
    #     "'ngo': Non-GovernmentaL Organization A non-profit charity or civil society group that operates independently of government. Even when a organization has profitable movement, but they is more charity stil make it ngo, a relaxed difinition, here for official definition of NGO.\n"
    #         "- If a user is NGO for other topics, it still falls as an NGO.\n\n"
            
    #     "'siscientist/academic': Generally a researcher professor PhD student or expert affiliated with a university or research institute Their bio usually lists their credentials or field of study\n"
    #         "- When its user profiletweets texts）only personal casual things,it falls asa Citizen\n\n"
        
    #     "'journalist': A professional reporter, editor, news anchor, or columnist working for a media outlet or acting as an independent professional reporter Media coorperation or groups are also considered as Journalistn\n"
        
    #     "'politician': An elected official,a candidate running for office, or a recognized leader of a political party\n"
    #         "- If a user was a politian, even when it retires, it still a politian\n\n"
    
    #     "'others': Accounts that cannot be classified into the above categories This includes bots, spam accounts parody accounts or automated service feeds.\n\n"

    #     "User profile:\n"
    #     "Username: {username}\n"
    #     "Description: {description}\n"
    #     "is_verified: {is_verified}\n"
    #     "interaction count: {interaction}\n\n"

    #     "Recent behavior (including most recenet tweets tweeted and other's replies or other's tweets mentioned):\n"
    #     "Tips: Focus on the content to infer user type\n"
    #     "Tweets that user most recently tweeted: {tweet_t_text}\n"
    #     "Replies that other users mentioned the user: {reply_text}\n"
    #     "Tweet mentioned that other user tweeted tweets mentioning the user: {tweet_m_text}\n\n"
        
    #     "Your Response:\n"
    #     "Classify the user based on the above information and provide your answer below.\n\n"
    #     #force m to only output the label
    #     "CRITICAL: Respond with ONLY the category name in lowercase. "
    #     "No explanations. No punctuation. Just one word.\n\n"
    #     "Provide only the label as your answer (one word, lowercase)"
    #     "Answer:"
    # )

    # simplified:
    prompt_template: str = (
    "You are an expert social scientist specializing in social media discourse analysis and actor classification. "
    "Your task is to classify a Twitter user into ONE of the following 8 categories based on their profile and recent activity.\n\n"
    
    "Pre-defined labels: {labels}\n\n"
    
    "Label definitions:\n\n"
    
    "'activist': An individual whose PRIMARY ROLE is advocating for a specific social, political, or environmental cause. "
    "Their content consistently promotes awareness or demands change.\n"
    "Key indicators:\n"
    "  - Bio explicitly states activist role (e.g., 'Climate activist', 'Organizer', 'Campaigner')\n"
    "  - Consistently mobilizes others through fundraisers, rallies, or coordinated campaigns\n"
    "  - Activism for ANY social topic counts as activist (not just climate)\n"
    "Important: If uncertain between activist and citizen, check if bio states activist role. "
    "If no explicit activist role → classify as citizen.\n\n"
    
    "'citizen': A general member of the public with a personal account. "
    "Shares mixed content about daily life, hobbies, personal thoughts, or opinions. "
    "Does NOT represent an institution or have a professional advocacy role in their bio.\n"
    "Key indicators:\n"
    "  - No professional role stated in bio\n"
    "  - Mix of personal and topical content\n"
    "  - May express strong opinions or share news, but does not organize/mobilize others\n"
    "Important: A citizen may care deeply about issues and tweet about them occasionally, "
    "but this is NOT their primary identity or profession.\n\n"
    
    "'scientist/academic': A researcher, professor, PhD student, or expert affiliated with a university or research institute. "
    "Bio typically lists credentials, field of study, or institutional affiliation.\n"
    "Key indicators:\n"
    "  - Bio mentions: PhD, Professor, Researcher, 'studying at', university affiliation\n"
    "  - Credentials in name or bio (e.g., 'Dr.', 'PhD candidate')\n"
    "Important: Even if tweets include personal content, if bio shows academic credentials → scientist/academic. "
    "Only classify as citizen if ZERO academic credentials are present.\n\n"
    
    "'journalist': A professional reporter, editor, news anchor, columnist, or media worker. "
    "Works for a media outlet or acts as an independent professional journalist. "
    "Media organizations/companies are also classified as journalist.\n"
    "Key indicators:\n"
    "  - Bio mentions media outlet (e.g., 'Reporter at CNN', 'Editor at NYT')\n"
    "  - Professional media role stated (e.g., 'Journalist', 'News anchor')\n"
    "  - Media company accounts\n\n"
    
    "'politician': An elected official, candidate running for office, or recognized leader of a political party.\n"
    "Key indicators:\n"
    "  - Bio states political position (e.g., 'Senator', 'Mayor', 'Candidate for...')\n"
    "  - Former politicians count as politicians (e.g., 'Former Governor')\n\n"

    "'ngo': Non-Governmental Organization. A non-profit, charity, or civil society group operating independently of government. "
    "This uses a broad definition: even organizations with some revenue are classified as NGO if primarily charitable.\n"
    "Key indicators:\n"
    "  - Bio mentions: non-profit, charity, foundation, NGO\n"
    "  - Organization focused on social causes (not profit)\n"
    "  - NGOs for ANY topic count as NGO (not just climate)\n\n"

    "'organization': A for-profit corporation, business, government agency, or institutional account (e.g., university, college). "
    "This category excludes NGOs (non-profits) and media companies (classified as journalist).\n"
    "Key indicators:\n"
    "  - Company/brand account\n"
    "  - Government agency\n"
    "  - Educational institution (as organization, not individual academics)\n\n"
    
    "'others': Accounts that cannot be classified into the above categories. "
    "This includes bots, spam accounts, parody accounts, or automated service feeds.\n\n"
    
    "Classification priority:\n"
    "1. First, check bio for explicit professional role (journalist, politician, scientist, activist)\n"
    "2. If professional role found → use that category\n"
    "3. If organization/institutional account → check if NGO or for-profit\n"
    "4. If no clear professional role and personal account → classify as citizen\n"
    "5. Focus on WHO they are (identity/role), not just what they tweet about\n\n"
    
    "User profile:\n"
    "Username: {username}\n"
    "Description: {description}\n"
    "is_verified: {is_verified}\n"
    "interaction count: {interaction}\n\n"

    "Recent behavior:\n"
    "Tweets that user most recently tweeted: {tweet_t_text}\n"
    "Replies that other users mentioned the user: {reply_text}\n"
    "Tweet mentioned that other user tweeted tweets mentioning the user: {tweet_m_text}\n\n"
    
    "Your Response:\n"
    "Classify the user based on the above information and provide your answer below.\n\n"
    "CRITICAL: Respond with ONLY the category name in lowercase. "
    "No explanations. No punctuation. Just one word.\n\n"
    "Answer:"
    )

# --- Model-Specific Configurations ---

# 1. OpenAI Config (optional, for evaluation/tie-breaking)
OPENAI_CONFIG = LLMConfig(
    provider="openai",
    model_id="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    client=None,
    temperature=0.0,
    max_tokens=5,
    label_property="llm_label_openai"
)

# 2. Mixtral Config (LOCAL - Recommended for GPU clusters)
# # 4-bit quantization config (more stable than 8-bit for Mixtral)
# quantization_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_compute_dtype=torch.bfloat16,
#     bnb_4bit_use_double_quant=True,
#     bnb_4bit_quant_type="nf4",
# )

# Mixtral 8x7B Instruct is a powerful mixture-of-experts model
MIXTRAL_CONFIG = LLMConfig(
    provider="local",
    model_id="mistralai/Mixtral-8x7B-Instruct-v0.1",
    api_key=os.getenv("HF_TOKEN"),
    client=None,
    temperature=0.0,
    max_tokens=5,
    label_property="llm_label_mixtral",
    model_kwargs={
        "device_map": "auto",
        # "quantization_config": quantization_config,  # Proper 4-bit config
        "torch_dtype": torch.bfloat16,
    },
)

# Alternative: Smaller Mixtral for faster inference
MIXTRAL_8X22B_CONFIG = LLMConfig(
    provider="local",
    model_id="mistralai/Mixtral-8x22B-Instruct-v0.1",
    api_key=os.getenv("HF_TOKEN"),
    client=None,
    temperature=0.0,
    max_tokens=5,
    label_property="llm_label_mixtral_22b",
    model_kwargs={
        "device_map": "auto",
        "load_in_8bit": True,  # Recommended for this larger model
    }
)

# 3. Qwen Config (LOCAL)
# Qwen2.5 7B Instruct - Fast and efficient mainly for text generation instead of use VL, cause they are huge
QWEN_CONFIG = LLMConfig(
    provider="local",
    model_id="Qwen/Qwen2.5-7B-Instruct",
    api_key=os.getenv("HF_TOKEN"),
    client=None,
    temperature=0.0,
    max_tokens=5,
    label_property="llm_label_qwen",
    model_kwargs={
        "device_map": "auto",
        "load_in_8bit": False,
        # "torch_dtype": "auto",
    }
)

# Alternative: Larger Qwen model for better quality
QWEN_14B_CONFIG = LLMConfig(
    provider="local",
    model_id="Qwen/Qwen2.5-14B-Instruct",
    api_key=os.getenv("HF_TOKEN"),
    client=None,
    temperature=0.0,
    max_tokens=5,
    label_property="llm_label_qwen_14b",
    model_kwargs={
        "device_map": "auto",
        "load_in_8bit": False,
    }
)

# 4. Llama Config (LOCAL) - Alternative option
LLAMA_CONFIG = LLMConfig(
    provider="local",
    model_id="meta-llama/Llama-3.1-8B-Instruct",
    api_key=os.getenv("HF_TOKEN"),
    client=None,
    temperature=0.0,
    max_tokens=5,
    label_property="llm_label_llama",
    model_kwargs={
        "device_map": "auto",
        "load_in_8bit": False,
    }
)

# Legacy API configs (kept for backward compatibility)
LLAMA_CONFIG_GROQ = LLMConfig(
    provider="groq",
    model_id="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
    client=None,
    temperature=0.0,
    max_tokens=5,
    label_property="llm_label_llama",
    model_kwargs={}
)

QWEN_CONFIG_GROQ = LLMConfig(
    provider="groq",
    model_id="qwen/qwen3-32b",
    api_key=os.getenv("GROQ_API_KEY"),
    client=None,
    temperature=0.0,
    max_tokens=5,
    label_property="llm_label_qwen",
    model_kwargs={}
)

@dataclass
class GraphExportConfig:
    """Configuration for loading graph data for GNN training."""
    
    # Data paths
    data_dir: Path = DATA_DIR
    output_path: Path = DATA_DIR / "graph_data_with_masks.pt"
    
    # Feature configuration
    feature_properties: List[str] = field(default_factory=lambda: ["embedding"])
    feature_dim: int = 385  # Your actual embedding dimension
    
    # Label configuration
    label_property: str = "consensus_label"
    
    # Split configuration (NOTE: Currently using pre-existing splits from labeled_users_split.csv)
    use_presplit: bool = True 
    split_file: str = "labeled_users_split.csv" 
    
    # Legacy split parameters (kept for future use if needed)
    split_strategy: str = "random"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15  # Add for completeness

@dataclass
class GNNConfig:
    """Configuration for GNN model architecture."""
    
    # Model selection
    model_name: str = "DeepGraphSAGE"  # Options: "GraphSAGE", "DeepGraphSAGE"
    
    # Architecture for deep graph sage
    hidden_channels: int = 256
    num_layers: int = 4
    dropout: float = 0.3

    # GraphSAGE-specific, ""
    aggr: str = "mean"

    # True for deep models (3+ layers)
    use_batch_norm: bool = True 
    use_residual: bool = True

    checkpoint_dir: Path = Path("results/gnn/checkpoints") 
    
    def get_checkpoint_path(self, run_name: str) -> Path:
        """Get checkpoint path for specific run."""
        return self.checkpoint_dir / f"best_model_{run_name}.pt"

@dataclass
class GNNTrainingConfig:
    """Configuration for GNN training process."""
    # Default, changed these when training in case
    # Training hyperparameters
    epochs: int = 500
    learning_rate: float = 0.005
    weight_decay: float = 5e-4
    optimizer: str = "adam" 
    max_grad_norm: float = 1.0 # gradient clipping param

    # class imbalance
    use_class_weights: bool = False
    class_weight_strategy: str = "gentle" # many options in src/gnn/train.py

    # Warmup
    warmup_epochs: int = 15
    warmup_strategy: str = "linear"

    # Early stopping
    early_stopping_patience: int = 50
    early_stopping_delta: float = 0.0005
    early_stopping_metric: str = "val_loss"
    
    # Learning rate scheduling
    lr_scheduler: str = "plateau"
    lr_scheduler_factor: float = 0.5
    lr_scheduler_patience: int = 15
    lr_scheduler_min: float = 1e-6
    
    # Logging and checkpointing
    log_interval: int = 5
    save_checkpoints: bool = True
    use_tensorboard: bool = False

    track_per_class_metrics: bool = True
    log_confusion_matrix: bool = True
    
    # Reproducibility
    seed: int = 42
    
    # Output paths
    results_dir: Path = Path("results/gnn")
    run_name: str = "deep_sage_v1"
    
    def __post_init__(self):
        """Create results directories."""
        self.results_dir.mkdir(parents=True, exist_ok=True)
        (self.results_dir / 'checkpoints').mkdir(exist_ok=True)
        (self.results_dir / 'logs').mkdir(exist_ok=True)
        (self.results_dir / 'metrics').mkdir(exist_ok=True)
    
    @classmethod
    def create_test_config(cls, base_config: 'GNNTrainingConfig') -> 'GNNTrainingConfig':
        """Create config for quick pipeline testing."""
        test_config = replace(base_config)  # Copy

        test_config.learning_rate = 0.01  
        test_config.warmup_epochs = 0  
        test_config.early_stopping_patience = 999  
        test_config.save_checkpoints = False
        test_config.log_interval = 5  # Log every 5 epochs

        return test_config


# useless actually
@dataclass
class PipelineConfig:
    neo4j: Neo4jConfig = field(default_factory=Neo4jConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    # remove llm field - use QWEN_CONFIG/MIXTRAL_CONFIG directly instead
    export: GraphExportConfig = field(default_factory=GraphExportConfig)
    gnn: GNNConfig = field(default_factory=GNNConfig)
    cypher_queries: Dict[str, str] = field(
        default_factory=lambda: {
            "fetch_users_stratified": (
                #TODO: Complete the stratified sampling query, filter active users (around 24k nodes from 243k) based on interaction counts (redesign)
                # Stratified random sampling based on user interaction levels
                # Query is commented out since Neo4j is down - use parquet file instead
                ""
            ),
            "update_gnn_prediction": (
                "UNWIND $rows AS row "
                "MATCH (u:User {author_id: row.id}) "
                "SET u.gnn_prediction = row.prediction"
            ),
        }
    )

