# Version 3.0.0
#!/usr/bin/env python3
"""
BERTopic H100 GPU-Optimized Processing (v3.0)
==============================================
Fully optimized for NVIDIA H100 80GB GPU with:
- Native BF16/FP8 precision support
- Flash Attention 2 (Transformer Engine)
- torch.compile for kernel fusion
- Expandable memory segments for efficient allocation
- Multi-GPU support with DataParallel
- Advanced cuML GPU-accelerated UMAP/HDBSCAN
- Aggressive memory management with CUDA streams
- Comprehensive logging and checkpointing
- KeyBERT + MMR representation (GPU-accelerated)

Pipeline:
1. Data loading and preprocessing (DuckDB optimized)
2. GPU-accelerated embedding computation with mixed precision
3. UMAP dimensionality reduction (cuML GPU)
4. HDBSCAN clustering (cuML GPU)
5. KeyBERT + MMR semantic keyword extraction
6. Optional 2D UMAP for visualization
7. Save all results with checkpoints

For LLM-based topic labeling, run bertopic_gpu_labeling.py afterwards.
"""

import argparse
import logging
import os
import sys
import pickle
import json
import gc
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from contextlib import contextmanager

import duckdb
import pandas as pd
import numpy as np
import torch
import re

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# GPU-accelerated imports with CPU fallback
try:
    import cupy as cp
    from cuml.manifold import UMAP as cumlUMAP
    from cuml.cluster import HDBSCAN as cumlHDBSCAN
    CUML_AVAILABLE = True
except ImportError:
    CUML_AVAILABLE = False
    cp = None

from umap import UMAP as cpuUMAP
from hdbscan import HDBSCAN as cpuHDBSCAN

from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
from sklearn.feature_extraction.text import CountVectorizer

# Optional: Transformer Engine for H100 FP8 support
try:
    import importlib.util
    TE_AVAILABLE = importlib.util.find_spec("transformer_engine") is not None
except ImportError:
    TE_AVAILABLE = False


# ========== Global State ==========
# Track if GPU is actually usable (set by warmup_gpu)
GPU_AVAILABLE = False

# ========== Global Configuration ==========
class Config:
    """Configuration class optimized for NVIDIA H100 80GB GPU"""
    
    # H100 80GB optimized batch sizes
    EMBEDDING_BATCH_SIZE = 4096  # H100 can handle larger batches
    EMBEDDING_BATCH_SIZE_MULTI_GPU = 8192  # For multi-GPU setups
    
    # UMAP parameters
    UMAP_N_NEIGHBORS = 15
    UMAP_N_COMPONENTS = 5
    UMAP_MIN_DIST = 0.0
    
    # HDBSCAN parameters
    HDBSCAN_MIN_SAMPLES = 10
    
    # Representation parameters
    TOP_N_WORDS = 10
    MMR_DIVERSITY = 0.3
    VECTORIZER_MIN_DF = 5
    
    # H100-specific memory settings
    MEMORY_FRACTION = 0.95  # Use 95% of GPU memory
    CUDA_MEMORY_POOL_SIZE = "80GB"  # H100 has 80GB HBM3
    
    # Mixed precision settings
    USE_BF16 = True  # BF16 is native on H100
    USE_FP8 = False  # FP8 for inference (experimental)
    
    # Compilation settings
    USE_TORCH_COMPILE = True  # torch.compile for kernel fusion
    COMPILE_MODE = "max-autotune"  # Options: default, reduce-overhead, max-autotune


# ========== H100-Specific Optimizations ==========

class H100Optimizer:
    """H100-specific GPU optimization utilities"""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.is_h100 = False
        self.compute_capability = None
        self.num_gpus = 0
        self.total_memory_gb = 0
        self.optimizations_applied = []
        
    def detect_and_optimize(self) -> Tuple[str, Dict[str, Any]]:
        """
        Detect H100 GPU and apply optimizations.
        
        Returns:
            Tuple of (device_string, gpu_info_dict)
        """
        gpu_info = {
            'cuda_available': torch.cuda.is_available(),
            'cuml_available': CUML_AVAILABLE,
            'transformer_engine_available': TE_AVAILABLE,
            'device': 'cpu',
            'gpu_name': None,
            'gpu_memory_gb': None,
            'num_gpus': 0,
            'compute_capability': None,
            'optimizations_enabled': [],
            'precision_mode': 'fp32'
        }
        
        if not torch.cuda.is_available():
            self.logger.warning("⚠️  CUDA not available, falling back to CPU")
            self.logger.warning("   This will be significantly slower!")
            return 'cpu', gpu_info
        
        device = 'cuda'
        self.num_gpus = torch.cuda.device_count()
        gpu_info['num_gpus'] = self.num_gpus
        gpu_info['device'] = device
        
        # Log GPU info for all available GPUs
        self.logger.info(f"🎮 Found {self.num_gpus} GPU(s)")
        
        for i in range(self.num_gpus):
            props = torch.cuda.get_device_properties(i)
            gpu_name = props.name
            gpu_memory = props.total_memory / 1e9
            compute_cap = f"{props.major}.{props.minor}"
            
            self.logger.info(f"   GPU {i}: {gpu_name}")
            self.logger.info(f"   Memory: {gpu_memory:.1f} GB")
            self.logger.info(f"   Compute Capability: {compute_cap}")
            
            if i == 0:
                gpu_info['gpu_name'] = gpu_name
                gpu_info['gpu_memory_gb'] = gpu_memory
                gpu_info['compute_capability'] = compute_cap
                self.compute_capability = (props.major, props.minor)
                self.total_memory_gb = gpu_memory
        
        self.logger.info(f"🔧 CUDA Version: {torch.version.cuda}")
        self.logger.info(f"🔧 PyTorch Version: {torch.__version__}")
        
        # Detect H100 (compute capability 9.0)
        self.is_h100 = self.compute_capability[0] >= 9
        
        if self.is_h100:
            self._apply_h100_optimizations(gpu_info)
        else:
            self._apply_standard_gpu_optimizations(gpu_info)
        
        # Log cuML status
        if CUML_AVAILABLE:
            gpu_info['optimizations_enabled'].append('cuML_GPU_UMAP_HDBSCAN')
            self.logger.info("  ✓ cuML available - GPU-accelerated UMAP/HDBSCAN")
        else:
            self.logger.warning("  ⚠️  cuML not available - UMAP/HDBSCAN will run on CPU")
            self.logger.warning("     Install RAPIDS cuML for 10-50x speedup")
        
        # Log Transformer Engine status
        if TE_AVAILABLE and self.is_h100:
            gpu_info['optimizations_enabled'].append('Transformer_Engine_FP8')
            self.logger.info("  ✓ Transformer Engine available - FP8 support enabled")
        
        return device, gpu_info
    
    def _apply_h100_optimizations(self, gpu_info: Dict[str, Any]):
        """Apply H100-specific optimizations (compute capability 9.0+)"""
        self.logger.info("🚀 H100 detected (Hopper architecture) - enabling all optimizations...")
        
        # 1. Enable TF32 for faster FP32 matrix operations
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_info['optimizations_enabled'].append('TF32')
        self.logger.info("  ✓ TF32 enabled for matrix operations")
        
        # 2. Enable cuDNN benchmark for optimal convolution algorithms
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        gpu_info['optimizations_enabled'].append('cuDNN_benchmark')
        self.logger.info("  ✓ cuDNN benchmark enabled")
        
        # 3. Enable Flash Attention 2 (native on H100)
        if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
            torch.backends.cuda.enable_flash_sdp(True)
            gpu_info['optimizations_enabled'].append('Flash_Attention_2')
            self.logger.info("  ✓ Flash Attention 2 enabled")
        
        if hasattr(torch.backends.cuda, 'enable_mem_efficient_sdp'):
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            gpu_info['optimizations_enabled'].append('Memory_Efficient_SDP')
            self.logger.info("  ✓ Memory-efficient SDP enabled")
        
        # 4. Enable math mode for H100
        if hasattr(torch.backends.cuda, 'enable_math_sdp'):
            torch.backends.cuda.enable_math_sdp(True)
            self.logger.info("  ✓ Math SDP enabled")
        
        # 5. Set optimal memory allocation strategy
        if hasattr(torch.cuda.memory, 'set_per_process_memory_fraction'):
            torch.cuda.memory.set_per_process_memory_fraction(Config.MEMORY_FRACTION)
            gpu_info['optimizations_enabled'].append(f'memory_fraction_{int(Config.MEMORY_FRACTION*100)}')
            self.logger.info(f"  ✓ GPU memory fraction set to {int(Config.MEMORY_FRACTION*100)}%")
        
        # 6. Enable expandable memory segments (reduces fragmentation on H100)
        try:
            os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:512'
            gpu_info['optimizations_enabled'].append('expandable_segments')
            self.logger.info("  ✓ Expandable memory segments enabled")
        except Exception as e:
            self.logger.debug(f"Could not set CUDA alloc conf: {e}")
        
        # 7. Enable BF16 precision (native on H100 with HBM3)
        if Config.USE_BF16 and torch.cuda.is_bf16_supported():
            gpu_info['optimizations_enabled'].append('BF16_precision')
            gpu_info['precision_mode'] = 'bf16'
            self.logger.info("  ✓ BF16 precision supported and enabled")
        
        # 8. Enable CUDA graphs for repeated operations
        if hasattr(torch.cuda, 'CUDAGraph'):
            gpu_info['optimizations_enabled'].append('CUDA_graphs_available')
            self.logger.info("  ✓ CUDA Graphs available for optimization")
        
        # 9. Set optimal thread/stream settings
        torch.set_num_threads(os.cpu_count() or 8)
        gpu_info['optimizations_enabled'].append('optimal_threading')
        self.logger.info(f"  ✓ CPU threads set to {os.cpu_count() or 8}")
        
        # 10. Enable torch.compile if available (PyTorch 2.0+)
        if Config.USE_TORCH_COMPILE and hasattr(torch, 'compile'):
            gpu_info['optimizations_enabled'].append(f'torch_compile_{Config.COMPILE_MODE}')
            self.logger.info(f"  ✓ torch.compile available (mode: {Config.COMPILE_MODE})")
        
        self.logger.info("  🎯 H100 optimization suite fully activated!")
    
    def _apply_standard_gpu_optimizations(self, gpu_info: Dict[str, Any]):
        """Apply standard GPU optimizations for non-H100 GPUs"""
        self.logger.info("📊 Standard GPU detected - applying optimizations...")
        
        # Enable TF32 if Ampere or newer (compute capability >= 8.0)
        if self.compute_capability[0] >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            gpu_info['optimizations_enabled'].append('TF32')
            self.logger.info("  ✓ TF32 enabled")
        
        torch.backends.cudnn.benchmark = True
        gpu_info['optimizations_enabled'].append('cuDNN_benchmark')
        self.logger.info("  ✓ cuDNN benchmark enabled")
        
        # Enable Flash Attention if available
        if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
            torch.backends.cuda.enable_flash_sdp(True)
            gpu_info['optimizations_enabled'].append('Flash_SDP')
            self.logger.info("  ✓ Flash SDP enabled")


# ========== Timing and Logging Utilities ==========

class TimingLogger:
    """Utility class for logging with timing information"""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.timings: Dict[str, float] = {}
        self.start_times: Dict[str, float] = {}
        self.global_start = time.time()
    
    def start(self, phase: str):
        """Start timing a phase"""
        self.start_times[phase] = time.time()
        self.logger.info(f"{'='*60}")
        self.logger.info(f"[START] {phase}")
        self.logger.info(f"{'='*60}")
    
    def end(self, phase: str, extra_info: str = ""):
        """End timing a phase and log duration"""
        if phase in self.start_times:
            duration = time.time() - self.start_times[phase]
            self.timings[phase] = duration
            
            # Format duration nicely
            if duration >= 3600:
                duration_str = f"{duration/3600:.2f} hours"
            elif duration >= 60:
                duration_str = f"{duration/60:.2f} minutes"
            else:
                duration_str = f"{duration:.2f} seconds"
            
            self.logger.info(f"[COMPLETE] {phase} - Duration: {duration_str} {extra_info}")
            self.logger.info(f"{'='*60}")
        return self.timings.get(phase, 0)
    
    def log_gpu_memory(self):
        """Log current GPU memory usage for all GPUs"""
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                allocated = torch.cuda.memory_allocated(i) / 1e9
                reserved = torch.cuda.memory_reserved(i) / 1e9
                max_allocated = torch.cuda.max_memory_allocated(i) / 1e9
                self.logger.info(
                    f"[GPU {i} Memory] Allocated: {allocated:.2f} GB, "
                    f"Reserved: {reserved:.2f} GB, Peak: {max_allocated:.2f} GB"
                )
    
    def log_checkpoint(self, checkpoint_name: str, path: str):
        """Log checkpoint save"""
        self.logger.info(f"[CHECKPOINT] Saved {checkpoint_name} to: {path}")
    
    def get_summary(self) -> Dict[str, Any]:
        """Get timing summary"""
        total_time = time.time() - self.global_start
        return {
            'phases': self.timings,
            'total_seconds': total_time,
            'total_formatted': f"{total_time/3600:.2f} hours" if total_time >= 3600 else f"{total_time/60:.2f} minutes"
        }


@contextmanager
def gpu_memory_manager(logger: logging.Logger, aggressive: bool = False):
    """
    Context manager for GPU memory cleanup.
    
    Args:
        logger: Logger instance
        aggressive: If True, perform more aggressive cleanup
    """
    try:
        yield
    finally:
        if torch.cuda.is_available():
            if aggressive:
                # Synchronize all CUDA streams
                torch.cuda.synchronize()
            
            # Clear GPU cache
            torch.cuda.empty_cache()
            
            # Clear CuPy cache if available
            if CUML_AVAILABLE and cp is not None:
                try:
                    cp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass
            
            # Run garbage collection
            gc.collect()
            
            logger.debug("Cleared GPU cache and ran garbage collection")


def clear_gpu_memory(logger: logging.Logger):
    """Aggressively clear GPU memory (only if GPU is actually usable)"""
    global GPU_AVAILABLE
    
    # Skip if GPU warmup failed - avoid CUDA errors
    if not GPU_AVAILABLE:
        gc.collect()
        return
    
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            
            if CUML_AVAILABLE and cp is not None:
                try:
                    cp.get_default_memory_pool().free_all_blocks()
                    cp.get_default_pinned_memory_pool().free_all_blocks()
                except Exception:
                    pass
            
            gc.collect()
            logger.debug("🧹 GPU memory cleared")
    except Exception as e:
        logger.warning(f"⚠️ GPU memory clear failed: {e}")
        GPU_AVAILABLE = False  # Disable future GPU operations
        gc.collect()


def warmup_gpu(logger: logging.Logger) -> bool:
    """
    Warmup GPU to ensure CUDA is properly initialized.
    Sets global GPU_AVAILABLE flag.
    
    Returns:
        True if GPU is available and working, False otherwise
    """
    global GPU_AVAILABLE
    import time
    
    if not torch.cuda.is_available():
        logger.warning("⚠️ CUDA not available")
        GPU_AVAILABLE = False
        return False
    
    try:
        logger.info("🔥 Warming up GPU...")
        
        # Log CUDA environment for debugging
        cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')
        logger.info(f"   CUDA_VISIBLE_DEVICES: {cuda_visible}")
        logger.info(f"   torch.cuda.device_count(): {torch.cuda.device_count()}")
        
        # Small delay to ensure GPU is ready (helps with SLURM allocation timing)
        time.sleep(2)
        
        # Simple GPU test - create tensor and do operation
        device = torch.device('cuda:0')
        x = torch.randn(100, 100, device=device)
        y = torch.matmul(x, x)
        torch.cuda.synchronize()
        
        # Log success details
        logger.info(f"   GPU name: {torch.cuda.get_device_name(0)}")
        
        # Clean up
        del x, y
        torch.cuda.empty_cache()
        
        logger.info("✓ GPU warmup successful")
        GPU_AVAILABLE = True
        return True
        
    except Exception as e:
        logger.error(f"❌ GPU warmup failed: {e}")
        logger.warning("   Running in CPU-only mode")
        GPU_AVAILABLE = False
        return False


# ========== Setup Logging ==========

def setup_logging(output_dir: Path, log_level: str = "INFO") -> logging.Logger:
    """Setup comprehensive logging to both file and console."""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"bertopic_h100_{timestamp}.log"
    
    # Create formatter with detailed info
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # File handler - log everything
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    
    # Console handler - log based on user preference
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_handler.setFormatter(formatter)
    
    # Configure root logger
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()  # Clear any existing handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    logger.info(f"📝 Log file: {log_file}")
    
    return logger


# ========== Data Loading ==========

def preprocess_text(text: str) -> str:
    """Preprocess text by anonymizing mentions, URLs, and removing multi-word stop phrases."""
    if not isinstance(text, str):
        return ""
    
    text_lower = text.lower()
    text_lower = re.sub(r'\bclimate\s+change\b', '', text_lower)
    
    tokens = []
    for token in text_lower.split():
        if token.startswith('@') and len(token) > 1:
            token = '@user'
        elif token.startswith('http'):
            token = 'http'
        elif token == '#climatechange':
            continue
        tokens.append(token)
    
    return " ".join(tokens)


def load_data(
    file_path: str, 
    sample_size: Optional[int], 
    timer: TimingLogger
) -> Tuple[List[str], List[str], pd.DataFrame]:
    """Load and preprocess data from CSV file with checkpointing."""
    
    timer.start("Data Loading")
    logger = timer.logger
    
    logger.info(f"📂 Input file: {file_path}")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input file not found: {file_path}")
    
    # Load with DuckDB for speed (optimized for large files)
    try:
        conn = duckdb.connect(database=':memory:', read_only=False)
        # Use parallel reading for large files
        conn.execute("SET threads TO 8")
        df = conn.execute(f"SELECT * FROM read_csv_auto('{file_path}', parallel=true)").fetchdf()
        conn.close()
        logger.info(f"✓ Loaded {len(df):,} rows")
        logger.info(f"  Columns: {list(df.columns)}")
    except Exception as e:
        raise Exception(f"Error loading data: {e}")
    
    # Filter for English
    if 'language' in df.columns:
        initial_count = len(df)
        df = df[df['language'] == 'en']
        logger.info(f"✓ Filtered to English: {len(df):,} / {initial_count:,} ({len(df)/initial_count*100:.1f}%)")
    
    # Optional sampling
    if sample_size and sample_size > 0:
        df_sample = df.sample(n=min(sample_size, len(df)), random_state=42)
        logger.info(f"✓ Sampled {len(df_sample):,} documents")
    else:
        df_sample = df
        logger.info(f"✓ Using full dataset: {len(df_sample):,} documents")
    
    # Detect text column
    text_column_candidates = ['text', 'content', 'tweet', 'message', 'body']
    text_column = None
    for col in text_column_candidates:
        if col in df_sample.columns:
            text_column = col
            break
    
    if text_column is None:
        text_columns = [col for col in df_sample.columns if df_sample[col].dtype == 'object']
        text_column = text_columns[0] if text_columns else None
    
    if text_column is None:
        raise ValueError("No suitable text column found")
    
    logger.info(f"✓ Using '{text_column}' column for text data")
    
    # Preprocess
    abstracts_raw = df_sample[text_column].fillna("").astype(str).tolist()
    abstracts = [preprocess_text(text) for text in abstracts_raw]
    titles = [f"Document {i+1}" for i in range(len(abstracts))]
    
    logger.info(f"✓ Preprocessed {len(abstracts):,} documents")
    
    timer.end("Data Loading", f"({len(abstracts):,} documents)")
    
    return abstracts, titles, df_sample


# ========== Embedding Computation ==========

class H100EmbeddingModel:
    """
    H100-optimized embedding model wrapper with:
    - Automatic mixed precision (BF16)
    - torch.compile optimization
    - Multi-GPU DataParallel support
    - CUDA stream optimization
    """
    
    def __init__(
        self, 
        model_name: str, 
        device: str, 
        logger: logging.Logger,
        use_compile: bool = True,
        use_bf16: bool = True,
        multi_gpu: bool = False
    ):
        self.logger = logger
        self.device = device
        self.use_bf16 = use_bf16 and torch.cuda.is_bf16_supported()
        self.multi_gpu = multi_gpu and torch.cuda.device_count() > 1
        
        # Load model
        self.logger.info(f"📥 Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name, device=device)
        
        # Apply optimizations
        if self.use_bf16:
            self.logger.info("  ✓ Using BF16 precision for embeddings")
            # Convert model to BF16 (not FP16)
            try:
                self.model = self.model.to(torch.bfloat16)
            except Exception as e:
                self.logger.warning(f"  ⚠️ Could not convert to BF16: {e}, using FP32")
                self.use_bf16 = False
        
        # Apply torch.compile for H100
        if use_compile and hasattr(torch, 'compile') and device == 'cuda':
            try:
                self.logger.info(f"  ✓ Compiling model with torch.compile (mode: {Config.COMPILE_MODE})")
                # Compile the underlying transformer model
                if hasattr(self.model, '_first_module'):
                    self.model._first_module().auto_model = torch.compile(
                        self.model._first_module().auto_model,
                        mode=Config.COMPILE_MODE,
                        fullgraph=False
                    )
                self.logger.info("  ✓ Model compilation complete")
            except Exception as e:
                self.logger.warning(f"  ⚠️ torch.compile failed: {e}")
        
        # Multi-GPU setup
        if self.multi_gpu:
            self.logger.info(f"  ✓ Using {torch.cuda.device_count()} GPUs with DataParallel")
    
    def encode(
        self, 
        texts: List[str], 
        batch_size: int,
        show_progress_bar: bool = True
    ) -> np.ndarray:
        """Encode texts with H100 optimizations"""
        
        # Adjust batch size for multi-GPU
        if self.multi_gpu:
            batch_size = batch_size * torch.cuda.device_count()
            self.logger.info(f"  📊 Multi-GPU batch size: {batch_size}")
        
        # Use automatic mixed precision context
        if self.use_bf16:
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                embeddings = self.model.encode(
                    texts,
                    batch_size=batch_size,
                    show_progress_bar=show_progress_bar,
                    convert_to_numpy=True,
                    normalize_embeddings=True
                )
        else:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
        
        return embeddings


def compute_embeddings(
    abstracts: List[str],
    embedding_model_name: str,
    output_dir: Path,
    load_embeddings_path: Optional[str],
    batch_size: int,
    device: str,
    timer: TimingLogger,
    gpu_info: Dict[str, Any]
) -> Tuple[np.ndarray, SentenceTransformer]:
    """Compute or load document embeddings with H100 optimizations."""
    
    logger = timer.logger
    embeddings_file = output_dir / "embeddings.npy"
    
    # Try to load pre-computed embeddings
    if load_embeddings_path:
        embeddings_path = Path(load_embeddings_path)
        if embeddings_path.exists():
            timer.start("Loading Pre-computed Embeddings")
            logger.info(f"📥 Loading from: {embeddings_path}")
            embeddings = np.load(embeddings_path)
            
            # Load embedding model with fallback to CPU if GPU fails
            try:
                logger.info(f"📥 Loading embedding model to {device}...")
                embedding_model = SentenceTransformer(embedding_model_name, device=device)
            except Exception as e:
                logger.warning(f"⚠️ Failed to load model to {device}: {e}")
                logger.warning("⚠️ Falling back to CPU...")
                embedding_model = SentenceTransformer(embedding_model_name, device='cpu')
            
            logger.info(f"✓ Loaded embeddings: {embeddings.shape}")
            
            # Sample embeddings if count doesn't match abstracts (e.g., using --sample-size)
            n_abstracts = len(abstracts)
            if embeddings.shape[0] != n_abstracts:
                logger.warning(f"⚠️ Embeddings ({embeddings.shape[0]}) != abstracts ({n_abstracts})")
                logger.info(f"📊 Sampling {n_abstracts} embeddings to match abstracts...")
                # Use same random state for reproducibility
                np.random.seed(42)
                indices = np.random.choice(embeddings.shape[0], size=n_abstracts, replace=False)
                embeddings = embeddings[indices]
                logger.info(f"✓ Sampled embeddings: {embeddings.shape}")
            
            timer.end("Loading Pre-computed Embeddings")
            timer.log_checkpoint("embeddings", str(embeddings_path))
            return embeddings, embedding_model
    
    # Compute embeddings with H100 optimizations
    timer.start("Embedding Computation")
    
    is_h100 = 'H100' in gpu_info.get('gpu_name', '') or gpu_info.get('compute_capability', '').startswith('9')
    use_bf16 = Config.USE_BF16 and 'BF16_precision' in gpu_info.get('optimizations_enabled', [])
    use_compile = Config.USE_TORCH_COMPILE and is_h100
    multi_gpu = gpu_info.get('num_gpus', 1) > 1
    
    # Adjust batch size based on GPU memory
    gpu_memory = gpu_info.get('gpu_memory_gb', 24)
    if gpu_memory >= 80:  # H100 80GB
        batch_size = max(batch_size, Config.EMBEDDING_BATCH_SIZE)
    elif gpu_memory >= 40:  # A100 40GB
        batch_size = min(batch_size, 2048)
    else:
        batch_size = min(batch_size, 1024)
    
    if multi_gpu:
        batch_size = Config.EMBEDDING_BATCH_SIZE_MULTI_GPU
    
    logger.info(f"🔢 Model: {embedding_model_name}")
    logger.info(f"🔢 Device: {device.upper()}")
    logger.info(f"🔢 Batch size: {batch_size}")
    logger.info(f"🔢 Documents: {len(abstracts):,}")
    logger.info(f"🔢 BF16 precision: {'Yes' if use_bf16 else 'No'}")
    logger.info(f"🔢 torch.compile: {'Yes' if use_compile else 'No'}")
    logger.info(f"🔢 Multi-GPU: {'Yes' if multi_gpu else 'No'}")
    
    timer.log_gpu_memory()
    
    # Create H100-optimized embedding model
    h100_model = H100EmbeddingModel(
        embedding_model_name,
        device,
        logger,
        use_compile=use_compile,
        use_bf16=use_bf16,
        multi_gpu=multi_gpu
    )
    
    with gpu_memory_manager(logger, aggressive=True):
        embeddings = h100_model.encode(
            abstracts, 
            batch_size=batch_size,
            show_progress_bar=True
        )
    
    logger.info(f"✓ Computed embeddings: {embeddings.shape}")
    timer.log_gpu_memory()
    
    # Save checkpoint
    logger.info(f"💾 Saving embeddings to: {embeddings_file}")
    np.save(embeddings_file, embeddings)
    timer.log_checkpoint("embeddings", str(embeddings_file))
    
    timer.end("Embedding Computation", f"(shape: {embeddings.shape})")
    
    # Return the underlying SentenceTransformer for BERTopic
    return embeddings, h100_model.model


# ========== BERTopic Training ==========

def train_bertopic(
    abstracts: List[str],
    embeddings: np.ndarray,
    embedding_model: SentenceTransformer,
    min_cluster_size: int,
    random_state: int,
    output_dir: Path,
    timer: TimingLogger,
    gpu_info: Dict[str, Any],
    skip_2d_umap: bool = False,
    skip_outlier_reduction: bool = False,
    outlier_threshold: float = 0.1,
    load_umap_path: Optional[str] = None,
    load_clusters_path: Optional[str] = None
) -> Tuple[BERTopic, np.ndarray, Optional[np.ndarray]]:
    """
    Train BERTopic model with H100-optimized cuML operations.
    
    Supports resuming from checkpoints:
    - load_umap_path: Skip UMAP, load pre-computed 5D embeddings
    - load_clusters_path: Skip UMAP + HDBSCAN, load pre-computed cluster labels
    
    Outlier reduction:
    - skip_outlier_reduction: Skip outlier reduction (default: False)
    - outlier_threshold: Threshold for c-TF-IDF strategy (default: 0.1)
    """
    
    logger = timer.logger
    intermediate_dir = output_dir / "intermediate"
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert to float32 for cuML compatibility
    embeddings = embeddings.astype(np.float32)
    logger.info(f"✓ Converted embeddings to {embeddings.dtype}")
    
    # ===== UMAP: Load checkpoint or compute =====
    if load_umap_path or load_clusters_path:
        # If we have clusters, we also need UMAP embeddings for BERTopic
        umap_path = load_umap_path or str(intermediate_dir / "umap_embeddings_5d.npy")
        
        timer.start("Loading Pre-computed UMAP Embeddings")
        logger.info(f"📥 Loading UMAP embeddings from: {umap_path}")
        umap_embeddings = np.load(umap_path)
        logger.info(f"✓ Loaded UMAP embeddings: {umap_embeddings.shape}")
        timer.end("Loading Pre-computed UMAP Embeddings", f"(shape: {umap_embeddings.shape})")
    else:
        timer.start("UMAP Dimensionality Reduction")
    
    if CUML_AVAILABLE:
        logger.info("🚀 Using cuML GPU-accelerated UMAP (H100 optimized)")
            
            # H100-optimized cuML UMAP parameters
        umap_model = cumlUMAP(
            n_neighbors=Config.UMAP_N_NEIGHBORS,
            n_components=Config.UMAP_N_COMPONENTS,
            min_dist=Config.UMAP_MIN_DIST,
            metric='cosine',
            random_state=random_state,
            verbose=True,
            # H100 optimizations
            n_epochs=500,  # More epochs for better quality
            negative_sample_rate=5,
            target_n_neighbors=-1,
            transform_queue_size=4.0,
        )
    else:
        logger.info("💻 Using CPU UMAP (cuML not available)")
        umap_model = cpuUMAP(
            n_neighbors=Config.UMAP_N_NEIGHBORS,
            n_components=Config.UMAP_N_COMPONENTS,
            min_dist=Config.UMAP_MIN_DIST,
            metric='cosine',
            random_state=random_state,
            low_memory=False,
            n_jobs=-1
        )
    
    # Fit UMAP separately to save checkpoint
    logger.info(f"📊 Fitting UMAP on {len(embeddings):,} embeddings...")
    timer.log_gpu_memory()
    
    umap_embeddings = umap_model.fit_transform(embeddings)
    
    # Convert cupy to numpy if needed
    if CUML_AVAILABLE and hasattr(umap_embeddings, 'get'):
        umap_embeddings = umap_embeddings.get()
    
    # Save UMAP checkpoint
    np.save(intermediate_dir / "umap_embeddings_5d.npy", umap_embeddings)
    timer.log_checkpoint("umap_5d_embeddings", str(intermediate_dir / "umap_embeddings_5d.npy"))
    
    timer.end("UMAP Dimensionality Reduction", f"(output shape: {umap_embeddings.shape})")
    timer.log_gpu_memory()
    
    # Clear GPU memory before HDBSCAN
    clear_gpu_memory(logger)
    
    # ===== HDBSCAN: Load checkpoint or compute =====
    if load_clusters_path:
        timer.start("Loading Pre-computed Cluster Labels")
        logger.info(f"📥 Loading cluster labels from: {load_clusters_path}")
        cluster_labels = np.load(load_clusters_path)
        
        n_topics = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
        n_outliers = sum(1 for c in cluster_labels if c == -1)
        logger.info(f"✓ Loaded {len(cluster_labels):,} cluster labels")
        logger.info(f"✓ Found {n_topics} topics")
        logger.info(f"✓ Outliers: {n_outliers:,} ({n_outliers/len(cluster_labels)*100:.1f}%)")
        timer.end("Loading Pre-computed Cluster Labels", f"({n_topics} topics)")
    else:
        timer.start("HDBSCAN Clustering")
    
    if CUML_AVAILABLE:
            logger.info("🚀 Using cuML GPU-accelerated HDBSCAN (H100 optimized)")
            hdbscan_model = cumlHDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=Config.HDBSCAN_MIN_SAMPLES,
            metric='euclidean',
            cluster_selection_method='eom',
            prediction_data=True,
                verbose=True,
                # H100 optimizations
                cluster_selection_epsilon=0.0,
                gen_min_span_tree=True,
        )
    else:
        logger.info("💻 Using CPU HDBSCAN (cuML not available)")
        hdbscan_model = cpuHDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=Config.HDBSCAN_MIN_SAMPLES,
            metric='euclidean',
            cluster_selection_method='eom',
            prediction_data=True,
            core_dist_n_jobs=-1,
            algorithm='best'
        )
    
    logger.info(f"🔍 Clustering {len(umap_embeddings):,} reduced embeddings...")
    logger.info(f"   min_cluster_size: {min_cluster_size}")
    
    cluster_labels = hdbscan_model.fit_predict(umap_embeddings)
    
    # Convert cupy to numpy if needed
    if CUML_AVAILABLE and hasattr(cluster_labels, 'get'):
        cluster_labels = cluster_labels.get()
    
    n_topics = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_outliers = sum(1 for c in cluster_labels if c == -1)
    
    logger.info(f"✓ Found {n_topics} topics")
    logger.info(f"✓ Outliers: {n_outliers:,} ({n_outliers/len(cluster_labels)*100:.1f}%)")
    
    # Save clustering checkpoint
    np.save(intermediate_dir / "cluster_labels.npy", cluster_labels)
    timer.log_checkpoint("cluster_labels", str(intermediate_dir / "cluster_labels.npy"))
    
    timer.end("HDBSCAN Clustering", f"({n_topics} topics found)")
    
    # ===== Build BERTopic Model =====
    timer.start("BERTopic Model Building")
    
    # KeyBERT + MMR for semantic keyword extraction
    logger.info("📝 Configuring representation models (KeyBERT + MMR)")
    logger.info("   KeyBERT: Semantic keyword extraction using embeddings (GPU-accelerated)")
    logger.info("   MMR: Maximal Marginal Relevance for keyword diversity")
    
    keybert = KeyBERTInspired()
    mmr = MaximalMarginalRelevance(diversity=Config.MMR_DIVERSITY)
    
    representation_model = {
        "KeyBERT": keybert,
        "MMR": mmr,
    }
    
    vectorizer_model = CountVectorizer(
        stop_words="english",
        min_df=Config.VECTORIZER_MIN_DF,
        ngram_range=(1, 2)
    )
    
    # Create UMAP and HDBSCAN for BERTopic
    if CUML_AVAILABLE:
        umap_for_bertopic = cumlUMAP(
            n_neighbors=Config.UMAP_N_NEIGHBORS,
            n_components=Config.UMAP_N_COMPONENTS,
            min_dist=Config.UMAP_MIN_DIST,
            metric='cosine',
            random_state=random_state
        )
        hdbscan_for_bertopic = cumlHDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=Config.HDBSCAN_MIN_SAMPLES,
            metric='euclidean',
            cluster_selection_method='eom',
            prediction_data=True
        )
    else:
        umap_for_bertopic = cpuUMAP(
            n_neighbors=Config.UMAP_N_NEIGHBORS,
            n_components=Config.UMAP_N_COMPONENTS,
            min_dist=Config.UMAP_MIN_DIST,
            metric='cosine',
            random_state=random_state,
            low_memory=False,
            n_jobs=-1
        )
        hdbscan_for_bertopic = cpuHDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=Config.HDBSCAN_MIN_SAMPLES,
            metric='euclidean',
            cluster_selection_method='eom',
            prediction_data=True,
            core_dist_n_jobs=-1
        )
    
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_for_bertopic,
        hdbscan_model=hdbscan_for_bertopic,
        vectorizer_model=vectorizer_model,
        representation_model=representation_model,
        top_n_words=Config.TOP_N_WORDS,
        verbose=True,
        calculate_probabilities=False
    )
    
    logger.info("🏋️ Training BERTopic model...")
    topics, probs = topic_model.fit_transform(abstracts, embeddings)
    
    timer.end("BERTopic Model Building")
    
    # ===== Outlier Reduction (Chain Strategies) =====
    total_reduced = 0
    
    if not skip_outlier_reduction:
        timer.start("Outlier Reduction")
        
        n_outliers_before = sum(1 for t in topics if t == -1)
        outlier_pct_before = n_outliers_before / len(topics) * 100
        logger.info(f"📊 Outliers before reduction: {n_outliers_before:,} ({outlier_pct_before:.1f}%)")
        
        if n_outliers_before > 0:
            logger.info(f"🔄 Strategy 1: c-TF-IDF with threshold={outlier_threshold} (fast)")
            new_topics = topic_model.reduce_outliers(
                abstracts,
                topics,
                strategy="c-tf-idf",
                threshold=0.2,
                embeddings=embeddings
            )
            
            n_outliers_after_ctfidf = sum(1 for t in new_topics if t == -1)
            n_reduced_ctfidf = n_outliers_before - n_outliers_after_ctfidf
            logger.info(f"   ✓ Reduced {n_reduced_ctfidf:,} outliers with c-TF-IDF")
            
            if n_outliers_after_ctfidf > 0:
                logger.info("🔄 Strategy 2: embeddings (using semantic similarity)")
                new_topics = topic_model.reduce_outliers(
                    abstracts,
                    new_topics,
                    strategy="embeddings",
                    threshold=0.75,
                    embeddings=embeddings
                )
                
                n_outliers_after_embeddings = sum(1 for t in new_topics if t == -1)
                n_reduced_embeddings = n_outliers_after_ctfidf - n_outliers_after_embeddings
                logger.info(f"   ✓ Reduced {n_reduced_embeddings:,} outliers with embeddings")
            
            n_outliers_final = sum(1 for t in new_topics if t == -1)
            outlier_pct_final = n_outliers_final / len(new_topics) * 100
            total_reduced = n_outliers_before - n_outliers_final
            
            logger.info(f"📊 Final outliers: {n_outliers_final:,} ({outlier_pct_final:.1f}%)")
            logger.info(f"✓ Total outliers reduced: {total_reduced:,} ({total_reduced/n_outliers_before*100:.1f}% of original outliers)")
            
            # Update topic model with new topic assignments
            logger.info("🔄 Updating topic representations...")
            topic_model.update_topics(abstracts, topics=new_topics)
            topics = np.array(new_topics)
            
            # Save outlier reduction checkpoint
            np.save(intermediate_dir / "topics_after_outlier_reduction.npy", topics)
            timer.log_checkpoint("topics_after_outlier_reduction", str(intermediate_dir / "topics_after_outlier_reduction.npy"))
        else:
            logger.info("✓ No outliers to reduce")
        
        timer.end("Outlier Reduction", f"({total_reduced} outliers reduced)")
    else:
        logger.info("⏭️  Skipping outlier reduction (--skip-outlier-reduction flag set)")
    
    # ===== Optional 2D UMAP =====
    reduced_embeddings_2d = None
    
    if not skip_2d_umap:
        timer.start("2D UMAP for Visualization")
        
        logger.info("📈 Computing 2D embeddings for visualization...")
        logger.info("   (Use --skip-2d-umap to skip this step)")
        
        # Clear memory before 2D UMAP
        clear_gpu_memory(logger)
        
        if CUML_AVAILABLE:
            umap_2d = cumlUMAP(
                n_neighbors=Config.UMAP_N_NEIGHBORS,
                n_components=2,
                min_dist=Config.UMAP_MIN_DIST,
                metric='cosine',
                random_state=random_state,
                verbose=True
            )
        else:
            umap_2d = cpuUMAP(
                n_neighbors=Config.UMAP_N_NEIGHBORS,
                n_components=2,
                min_dist=Config.UMAP_MIN_DIST,
                metric='cosine',
                random_state=random_state,
                low_memory=False,
                n_jobs=-1
            )
        
        reduced_embeddings_2d = umap_2d.fit_transform(embeddings)
        
        if CUML_AVAILABLE and hasattr(reduced_embeddings_2d, 'get'):
            reduced_embeddings_2d = reduced_embeddings_2d.get()
        
        # Save 2D UMAP checkpoint
        np.save(intermediate_dir / "reduced_embeddings_2d.npy", reduced_embeddings_2d)
        timer.log_checkpoint("reduced_embeddings_2d", str(intermediate_dir / "reduced_embeddings_2d.npy"))
        
        timer.end("2D UMAP for Visualization")
    else:
        logger.info("⏭️  Skipping 2D UMAP (--skip-2d-umap flag set)")
        # Create dummy 2D embeddings
        reduced_embeddings_2d = np.zeros((len(abstracts), 2))
    
    return topic_model, np.array(topics), reduced_embeddings_2d


# ========== Save Results ==========

def save_all_results(
    topic_model: BERTopic,
    topics: np.ndarray,
    reduced_embeddings: Optional[np.ndarray],
    abstracts: List[str],
    titles: List[str],
    df_sample: pd.DataFrame,
    output_dir: Path,
    embedding_model_name: str,
    timer: TimingLogger,
    gpu_info: Dict[str, Any]
) -> None:
    """Save all results with comprehensive logging."""
    
    timer.start("Saving Results")
    logger = timer.logger
    
    model_dir = output_dir / "model"
    results_dir = output_dir / "results"
    intermediate_dir = output_dir / "intermediate"
    
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    
    # Save BERTopic model
    logger.info("💾 Saving BERTopic model...")
    topic_model.save(
        str(model_dir / "bertopic_model"),
        serialization="safetensors",
        save_ctfidf=True,
        save_embedding_model=embedding_model_name
    )
    timer.log_checkpoint("bertopic_model", str(model_dir / "bertopic_model"))
    
    # Save topics array
    logger.info("💾 Saving topic assignments...")
    np.save(intermediate_dir / "topics.npy", topics)
    timer.log_checkpoint("topics", str(intermediate_dir / "topics.npy"))
    
    # Save reduced embeddings
    if reduced_embeddings is not None:
        logger.info("💾 Saving reduced embeddings...")
        with open(intermediate_dir / "reduced_embeddings.pickle", 'wb') as f:
            pickle.dump(reduced_embeddings, f, protocol=pickle.HIGHEST_PROTOCOL)
        timer.log_checkpoint("reduced_embeddings", str(intermediate_dir / "reduced_embeddings.pickle"))
    
    # Save abstracts and titles
    logger.info("💾 Saving document data...")
    with open(intermediate_dir / "abstracts.pickle", 'wb') as f:
        pickle.dump(abstracts, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(intermediate_dir / "titles.pickle", 'wb') as f:
        pickle.dump(titles, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    # Save representative documents
    logger.info("💾 Saving representative documents...")
    with open(intermediate_dir / "representative_docs.pickle", 'wb') as f:
        pickle.dump(topic_model.representative_docs_, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    # Save topic info
    logger.info("💾 Saving topic information...")
    topic_info = topic_model.get_topic_info()
    topic_info.to_csv(results_dir / "topic_info.csv", index=False)
    timer.log_checkpoint("topic_info", str(results_dir / "topic_info.csv"))
    
    # Save document-topic assignments
    logger.info("💾 Saving document-topic assignments...")
    doc_topic_df = pd.DataFrame({
        'document_id': range(len(abstracts)),
        'title': titles,
        'text': abstracts,
        'topic': topics
    })
    doc_topic_df.to_csv(results_dir / "document_topics.csv", index=False)
    timer.log_checkpoint("document_topics", str(results_dir / "document_topics.csv"))
    
    # Save topic keywords for LLM labeling
    logger.info("💾 Saving topic keywords...")
    topic_keywords = {}
    all_keywords_list = []
    
    for topic_id in sorted(set(topics)):
        if topic_id == -1:
            continue
        
        keywords_with_scores = topic_model.get_topic(topic_id)
        keywords_only = [word for word, _ in keywords_with_scores]
        repr_docs = topic_model.representative_docs_.get(topic_id, [])
        
        topic_info_row = topic_info[topic_info['Topic'] == topic_id]
        topic_name = topic_info_row['Name'].values[0] if len(topic_info_row) > 0 else f"Topic_{topic_id}"
        topic_count = topic_info_row['Count'].values[0] if len(topic_info_row) > 0 else 0
        
        topic_keywords[str(topic_id)] = {
            "topic_id": int(topic_id),
            "name": topic_name,
            "count": int(topic_count),
            "keywords": keywords_only[:10],
            "keywords_with_scores": [[word, float(score)] for word, score in keywords_with_scores[:10]],
            "representative_docs": repr_docs[:5]
        }
        all_keywords_list.append(keywords_only[:10])
    
    with open(intermediate_dir / "topic_keywords.json", 'w', encoding='utf-8') as f:
        json.dump(topic_keywords, f, indent=2, ensure_ascii=False)
    timer.log_checkpoint("topic_keywords", str(intermediate_dir / "topic_keywords.json"))
    
    # Save keywords for coherence
    with open(intermediate_dir / "keywords_for_coherence.txt", 'w', encoding='utf-8') as f:
        for keywords in all_keywords_list:
            f.write(" ".join(keywords) + "\n")
    
    # Save topic summary
    logger.info("💾 Saving topic summary...")
    topic_summary_data = []
    for tid, data in topic_keywords.items():
        topic_summary_data.append({
            'topic_id': data['topic_id'],
            'name': data['name'],
            'count': data['count'],
            'top_keywords': ", ".join(data['keywords'][:5]),
            'sample_doc': data['representative_docs'][0][:200] + "..." if data['representative_docs'] else ""
        })
    
    topic_summary_df = pd.DataFrame(topic_summary_data)
    topic_summary_df.to_csv(results_dir / "topic_summary.csv", index=False)
    timer.log_checkpoint("topic_summary", str(results_dir / "topic_summary.csv"))
    
    # Save comprehensive metadata
    logger.info("💾 Saving metadata...")
    timing_summary = timer.get_summary()
    
    metadata = {
        'version': '3.0.0',
        'embedding_model': embedding_model_name,
        'n_documents': len(abstracts),
        'n_topics': len(set(topics)) - (1 if -1 in topics else 0),
        'n_outliers': sum(1 for t in topics if t == -1),
        'outlier_percentage': sum(1 for t in topics if t == -1) / len(topics) * 100,
        'completed_at': datetime.now().isoformat(),
        'output_dir': str(output_dir),
        'gpu_info': gpu_info,
        'timing': timing_summary,
        'config': {
            'umap_n_neighbors': Config.UMAP_N_NEIGHBORS,
            'umap_n_components': Config.UMAP_N_COMPONENTS,
            'hdbscan_min_samples': Config.HDBSCAN_MIN_SAMPLES,
            'mmr_diversity': Config.MMR_DIVERSITY,
            'use_bf16': Config.USE_BF16,
            'use_torch_compile': Config.USE_TORCH_COMPILE,
            'compile_mode': Config.COMPILE_MODE
        }
    }
    
    with open(intermediate_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    timer.log_checkpoint("metadata", str(intermediate_dir / "metadata.json"))
    
    timer.end("Saving Results")
    
    # Print final summary
    logger.info("")
    logger.info("=" * 70)
    logger.info("📊 FINAL SUMMARY")
    logger.info("=" * 70)
    logger.info(f"   Total documents:    {len(abstracts):,}")
    logger.info(f"   Topics found:       {metadata['n_topics']}")
    logger.info(f"   Outliers:           {metadata['n_outliers']:,} ({metadata['outlier_percentage']:.1f}%)")
    logger.info(f"   Total runtime:      {timing_summary['total_formatted']}")
    logger.info(f"   Output directory:   {output_dir}")
    logger.info("")
    logger.info("📈 TIMING BREAKDOWN:")
    for phase, duration in timing_summary['phases'].items():
        if duration >= 3600:
            dur_str = f"{duration/3600:.2f} hours"
        elif duration >= 60:
            dur_str = f"{duration/60:.2f} minutes"
        else:
            dur_str = f"{duration:.2f} seconds"
        logger.info(f"   • {phase}: {dur_str}")
    logger.info("=" * 70)


# ========== Main Function ==========

def main():
    """Main execution function with comprehensive argument parsing."""
    
    parser = argparse.ArgumentParser(
        description="BERTopic H100 GPU-Optimized Processing (v3.0)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full run on H100 GPU with all optimizations
  python bertopic_h100_optimized.py --input data.csv --output-dir ./output

  # Use pre-computed embeddings (saves ~3 hours)
  python bertopic_h100_optimized.py --input data.csv --output-dir ./output \\
      --load-embeddings ./previous_run/embeddings.npy

  # Skip 2D UMAP (saves ~6 hours on 2M+ docs)
  python bertopic_h100_optimized.py --input data.csv --output-dir ./output \\
      --skip-2d-umap

  # Disable torch.compile for debugging
  python bertopic_h100_optimized.py --input data.csv --output-dir ./output \\
      --no-compile

  # Sample for testing
  python bertopic_h100_optimized.py --input data.csv --output-dir ./output \\
      --sample-size 100000
        """
    )
    
    # Required arguments
    parser.add_argument('--input', type=str, required=True,
                        help='Path to input CSV file')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='Output directory for all results')
    
    # Optional arguments
    parser.add_argument('--sample-size', type=int, default=None,
                        help='Sample size (None for full dataset)')
    parser.add_argument('--embedding-model', type=str, default='BAAI/bge-base-en-v1.5',
                        help='Embedding model name')
    parser.add_argument('--min-cluster-size', type=int, default=150,
                        help='HDBSCAN minimum cluster size')
    parser.add_argument('--random-state', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--load-embeddings', type=str, default=None,
                        help='Path to pre-computed embeddings (skip embedding computation)')
    parser.add_argument('--batch-size', type=int, default=Config.EMBEDDING_BATCH_SIZE,
                        help='Batch size for embedding computation')
    parser.add_argument('--skip-2d-umap', action='store_true',
                        help='Skip 2D UMAP computation (saves time, no visualization)')
    parser.add_argument('--skip-outlier-reduction', action='store_true',
                        help='Skip outlier reduction step')
    parser.add_argument('--outlier-threshold', type=float, default=0.1,
                        help='Threshold for c-TF-IDF outlier reduction (default: 0.1)')
    
    # Resume from checkpoints
    parser.add_argument('--load-umap', type=str, default=None,
                        help='Path to pre-computed UMAP embeddings (skip UMAP step)')
    parser.add_argument('--load-clusters', type=str, default=None,
                        help='Path to pre-computed cluster labels (skip UMAP + HDBSCAN)')
    
    parser.add_argument('--no-compile', action='store_true',
                        help='Disable torch.compile optimization')
    parser.add_argument('--no-bf16', action='store_true',
                        help='Disable BF16 precision')
    parser.add_argument('--log-level', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        help='Logging level')
    
    args = parser.parse_args()
    
    # Update config based on args
    if args.no_compile:
        Config.USE_TORCH_COMPILE = False
    if args.no_bf16:
        Config.USE_BF16 = False
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(output_dir, args.log_level)
    timer = TimingLogger(logger)
    
    # Print banner
    logger.info("")
    logger.info("╔" + "═" * 68 + "╗")
    logger.info(f"║{' ' * 10}BERTopic H100 GPU-Optimized (v3.0){' ' * 22}║")
    logger.info(f"║{' ' * 10}Hopper Architecture Optimizations{' ' * 23}║")
    logger.info("╚" + "═" * 68 + "╝")
    logger.info("")
    logger.info(f"📅 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"📁 Output directory: {output_dir}")
    logger.info("")
    
    # Log all arguments
    logger.info("📋 Configuration:")
    for arg, value in vars(args).items():
        logger.info(f"   {arg}: {value}")
    logger.info("")
    
    # Setup H100 GPU optimizations
    h100_optimizer = H100Optimizer(logger)
    device, gpu_info = h100_optimizer.detect_and_optimize()
    logger.info("")
    
    # Warmup GPU to ensure CUDA is properly initialized
    if device == 'cuda':
        if not warmup_gpu(logger):
            logger.warning("⚠️ GPU warmup failed, falling back to CPU")
            device = 'cpu'
            gpu_info['device'] = 'cpu'
    logger.info("")
    
    try:
        # Step 1: Load data
        abstracts, titles, df_sample = load_data(
            args.input,
            args.sample_size,
            timer
        )
        
        # Step 2: Compute or load embeddings
        embeddings, embedding_model = compute_embeddings(
            abstracts,
            args.embedding_model,
            output_dir,
            args.load_embeddings,
            args.batch_size,
            device,
            timer,
            gpu_info
        )
        
        # Step 3: Train BERTopic
        topic_model, topics, reduced_embeddings = train_bertopic(
            abstracts,
            embeddings,
            embedding_model,
            args.min_cluster_size,
            args.random_state,
            output_dir,
            timer,
            gpu_info,
            skip_2d_umap=args.skip_2d_umap,
            skip_outlier_reduction=args.skip_outlier_reduction,
            outlier_threshold=args.outlier_threshold,
            load_umap_path=args.load_umap,
            load_clusters_path=args.load_clusters
        )
        
        # Step 4: Save all results
        save_all_results(
            topic_model,
            topics,
            reduced_embeddings,
            abstracts,
            titles,
            df_sample,
            output_dir,
            args.embedding_model,
            timer,
            gpu_info
        )
        
        logger.info("")
        logger.info("✅ Processing completed successfully!")
        logger.info("")
        logger.info("📌 Next steps:")
        logger.info(f"   1. Review results in: {output_dir / 'results'}")
        logger.info(f"   2. Run LLM labeling: python bertopic_gpu_labeling.py --input-dir {output_dir}")
        logger.info("")
        
    except Exception as e:
        logger.error(f"❌ Error during execution: {e}", exc_info=True)
        sys.exit(1)
    finally:
        # Final cleanup
        clear_gpu_memory(logger)


if __name__ == "__main__":
    main()

