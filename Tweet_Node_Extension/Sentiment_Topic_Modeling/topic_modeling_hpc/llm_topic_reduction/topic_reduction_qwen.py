#!/usr/bin/env python3
"""
LLM-Assisted Topic Reduction for BERTopic using Qwen3-30B-A3B

Based on paper: "LLM-Assisted Topic Reduction for BERTopic on Social Media Data"
Authors: Wannes Janssens, Matthias Bogaert, Dirk Van den Poel

Implementation with:
- Multi-GPU tensor parallelism (4x A100 support)
- 3-level checkpoint system (micro, model, evaluation)
- Auto-resume functionality
- Complete audit trail
"""

import os
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from bertopic import BERTopic
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import logging


class TopicReductionManager:
    """Manages LLM-assisted topic reduction with checkpointing and evaluation"""
    
    def __init__(
        self,
        input_model_path: str,
        output_dir: str,
        model_name: str = "Qwen/Qwen3-30B-A3B",
        target_topics: int = 50,
        representation_type: str = "top10_keywords",
        checkpoint_interval_micro: int = 10,
        checkpoint_interval_model: int = 50,
        checkpoint_interval_eval: int = 100,
        topic_info_path: str = None,  # Path to enriched topic_info.csv
    ):
        self.input_model_path = input_model_path
        self.output_dir = Path(output_dir)
        self.model_name = model_name
        self.target_topics = target_topics
        self.representation_type = representation_type
        self.topic_info_path = topic_info_path
        
        # Checkpoint intervals
        self.checkpoint_interval_micro = checkpoint_interval_micro
        self.checkpoint_interval_model = checkpoint_interval_model
        self.checkpoint_interval_eval = checkpoint_interval_eval
        
        # Create directory structure
        self.setup_directories()
        
        # Setup logging
        self.setup_logging()
        
        # Initialize tracking
        self.merge_history = []
        self.metrics_history = []
        self._last_sampled_ids = set()  # Track sampled topics for validation
        self._enriched_reps = None  # Loaded from topic_info_path if provided
        
    def setup_directories(self):
        """Create output directory structure"""
        dirs = [
            self.output_dir,
            self.output_dir / "checkpoints" / "micro",
            self.output_dir / "checkpoints" / "models",
            self.output_dir / "checkpoints" / "evaluations",
            self.output_dir / "model",
            self.output_dir / "results",
            self.output_dir / "results" / "topic_info_checkpoints",
            self.output_dir / "evaluation",
            self.output_dir / "evaluation" / "visualizations",
            self.output_dir / "logs",
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
            
    def setup_logging(self):
        """Setup logging configuration"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = self.output_dir / "logs" / f"reduction_{timestamp}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def load_llm(self, num_gpus: int = 4):
        """Load Qwen3-30B-A3B with automatic GPU detection and memory allocation"""
        import math
        
        # Auto-detect available GPUs
        available = torch.cuda.device_count()
        if available == 0:
            raise RuntimeError("No CUDA devices found")
        
        num_gpus = min(num_gpus, available)
        
        self.logger.info(f"Loading {self.model_name} with {num_gpus} GPU(s)...")
        self.logger.info(f"Detected {available} GPU(s):")
        for i in range(available):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_mem_gb = torch.cuda.get_device_properties(i).total_memory / (1024**3)
            self.logger.info(f"  GPU {i}: {gpu_name} ({gpu_mem_gb:.1f} GB)")
        
        # 4-bit quantization config
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        
        # Auto-configure memory per GPU (leave 2GB headroom)
        max_memory = {}
        for i in range(num_gpus):
            total_gb = torch.cuda.get_device_properties(i).total_memory / (1024**3)
            headroom = 2.0
            usable_gb = max(1.0, math.floor(total_gb - headroom))
            max_memory[i] = f"{int(usable_gb)}GB"
        
        self.logger.info(f"Memory allocation: {max_memory}")
        
        try:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                device_map="auto",
                max_memory=max_memory,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
            )
            
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            
            self.logger.info("✓ Model loaded successfully")
            self.logger.info(f"  Device map: {model.hf_device_map}")
            
            return model, tokenizer
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
            
    def load_bertopic_model(self):
        """
        Load BERTopic model with all existing embeddings
        
        IMPORTANT: This loads the COMPLETE model including:
        - Document embeddings (already computed with BAAI/bge-base-en-v1.5)
        - Topic embeddings (already computed during training)
        - c-TF-IDF matrices (for keyword extraction)
        - Document-topic assignments
        
        We do NOT recompute any embeddings - we only use the LLM to decide
        which topics to merge, then BERTopic's merge_topics() handles the rest.
        """
        self.logger.info(f"Loading BERTopic model from {self.input_model_path}...")
        try:
            # Simple workaround for BERTopic v0.17.3 HF validation bug
            # Temporarily move to model directory and use relative path "."
            from sentence_transformers import SentenceTransformer
            import os
            
            model_path = Path(self.input_model_path)
            
            # Check if this is a valid local model
            if not model_path.exists():
                raise FileNotFoundError(f"Model directory not found: {model_path}")
            
            if not (model_path / "topics.json").exists():
                raise FileNotFoundError(f"Invalid BERTopic model (topics.json not found): {model_path}")
            
            self.logger.info("Loading from local safetensors format...")
            
            # Load embedding model that was used originally  
            embedding_model = SentenceTransformer("BAAI/bge-base-en-v1.5")
            
            # Workaround: change to model directory and load with "."
            original_dir = os.getcwd()
            os.chdir(model_path)
            try:
                topic_model = BERTopic.load(".", embedding_model=embedding_model)
            finally:
                os.chdir(original_dir)
            
            num_topics = len(topic_model.get_topics()) - 1  # Exclude -1
            self.logger.info(f"✓ BERTopic model loaded: {num_topics} topics")
            self.logger.info(f"✓ Using EXISTING embeddings (no recalculation needed)")
            return topic_model
        except Exception as e:
            self.logger.error(f"Failed to load BERTopic model: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            raise
            
    def find_latest_checkpoint(self) -> Optional[Dict]:
        """Find and load latest micro checkpoint for resume"""
        micro_dir = self.output_dir / "checkpoints" / "micro"
        checkpoints = sorted(micro_dir.glob("state_iter_*.json"))
        
        if not checkpoints:
            return None
            
        latest = checkpoints[-1]
        self.logger.info(f"Found checkpoint: {latest.name}")
        
        with open(latest, 'r') as f:
            state = json.load(f)
            
        return state
        
    def find_model_checkpoint_at(self, topics_remaining: int) -> Optional[str]:
        """Find closest model checkpoint to given topic count"""
        models_dir = self.output_dir / "checkpoints" / "models"
        checkpoints = list(models_dir.glob("model_*topics"))
        
        if not checkpoints:
            return None
            
        # Find closest checkpoint
        closest = min(
            checkpoints,
            key=lambda p: abs(int(p.name.split('_')[1].replace('topics', '')) - topics_remaining)
        )
        
        return str(closest / "bertopic_model")
        
    def save_micro_checkpoint(self, iteration: int, topics_remaining: int, last_merge: List[int]):
        """Save lightweight micro checkpoint"""
        checkpoint = {
            "iteration": iteration,
            "topics_remaining": topics_remaining,
            "last_merge": last_merge,
            "timestamp": datetime.now().isoformat(),
        }
        
        filepath = self.output_dir / "checkpoints" / "micro" / f"state_iter_{iteration:04d}.json"
        with open(filepath, 'w') as f:
            json.dump(checkpoint, f, indent=2)
            
    def save_model_checkpoint(self, topic_model: BERTopic, topics_remaining: int):
        """Save full BERTopic model checkpoint"""
        model_dir = self.output_dir / "checkpoints" / "models" / f"model_{topics_remaining}topics"
        model_dir.mkdir(parents=True, exist_ok=True)
        
        save_path = model_dir / "bertopic_model"
        topic_model.save(str(save_path), serialization="safetensors", save_ctfidf=True)
        self.logger.info(f"  → Model checkpoint saved: {topics_remaining} topics")
        
    def save_evaluation_checkpoint(self, topic_model: BERTopic, topics_remaining: int, documents: List[str]):
        """Compute and save evaluation metrics"""
        from Tweet_Node_Extension.Sentiment_Topic_Modeling.topic_modeling_hpc.llm_topic_reduction.topic_reduction_eval import compute_cv_coherence, compute_topic_diversity
        
        # Get top 10 keywords for each topic
        topics = topic_model.get_topics()
        topic_words = {}
        for topic_id, words in topics.items():
            if topic_id != -1:
                topic_words[topic_id] = [word for word, _ in words[:10]]
        
        # Compute metrics
        try:
            coherence = compute_cv_coherence(topic_words, documents)
        except Exception as e:
            self.logger.warning(f"Coherence calculation failed: {e}")
            coherence = 0.0
        diversity = compute_topic_diversity(topic_words)
        
        eval_data = {
            "topics_remaining": topics_remaining,
            "cv_coherence": float(coherence),
            "topic_diversity": float(diversity),
            "timestamp": datetime.now().isoformat(),
        }
        
        self.metrics_history.append(eval_data)
        
        # Save evaluation
        filepath = self.output_dir / "checkpoints" / "evaluations" / f"eval_{topics_remaining}topics.json"
        with open(filepath, 'w') as f:
            json.dump(eval_data, f, indent=2)
            
        self.logger.info(f"  → Evaluation: coherence={coherence:.4f}, diversity={diversity:.4f}")
        
    def load_enriched_representations(self) -> Dict[int, Dict]:
        """Load enriched representations from topic_info CSV
        
        Returns dict of topic_id -> {
            'keybert': [...],
            'mmr': [...],
            'tweets': [...]
        }
        """
        import ast
        
        if not self.topic_info_path or not Path(self.topic_info_path).exists():
            self.logger.warning(f"Topic info path not found: {self.topic_info_path}")
            return {}
        
        self.logger.info(f"Loading enriched representations from {self.topic_info_path}")
        df = pd.read_csv(self.topic_info_path)
        
        enriched = {}
        for _, row in df.iterrows():
            topic_id = row['Topic']
            if topic_id == -1:
                continue
            
            # Parse list columns safely
            def safe_parse(val):
                if pd.isna(val) or val == '' or val == '[]':
                    return []
                try:
                    return ast.literal_eval(val)
                except:
                    return []
            
            enriched[topic_id] = {
                'keybert': safe_parse(row.get('KeyBERT_Cleaned', '[]')),
                'mmr': safe_parse(row.get('MMR_Cleaned', '[]')),
                'tweets': safe_parse(row.get('Representative_Tweets', '[]')),
            }
        
        self.logger.info(f"✓ Loaded enriched representations for {len(enriched)} topics")
        return enriched
    
    def extract_topic_representations(self, topic_model: BERTopic) -> Dict[int, List[str]]:
        """Extract topic representations (top-10 keywords or LLM labels)"""
        topics = topic_model.get_topics()
        representations = {}
        
        for topic_id, words in topics.items():
            if topic_id == -1:  # Skip outliers
                continue
                
            if self.representation_type == "top10_keywords":
                # Use top 10 c-TF-IDF keywords
                keywords = [word for word, score in words[:10]]
                representations[topic_id] = keywords
                
        return representations
        
    def create_merge_prompt(self, topic_representations: Dict[int, List[str]], max_topics: int = 200) -> str:
        """Create prompt for LLM to identify most similar topics
        
        Uses enriched representations (KeyBERT, MMR, tweets) if available.
        
        Args:
            topic_representations: Dictionary of topic_id -> keywords
            max_topics: Maximum topics to include in prompt (to avoid context overflow)
        """
        import random
        
        # Load enriched representations if not already loaded
        if self._enriched_reps is None and self.topic_info_path:
            self._enriched_reps = self.load_enriched_representations()
        
        # Store sampled IDs for validation later
        if len(topic_representations) > max_topics:
            self.logger.info(f"Sampling {max_topics} out of {len(topic_representations)} topics for LLM prompt")
            sampled_ids = random.sample(list(topic_representations.keys()), max_topics)
            topic_representations = {tid: topic_representations[tid] for tid in sampled_ids}
        
        # Store for validation in reduce_topics
        self._last_sampled_ids = set(topic_representations.keys())
        
        # Check if we have enriched data
        use_enriched = self._enriched_reps and len(self._enriched_reps) > 0
        
        topic_list = []
        for topic_id, keywords in sorted(topic_representations.items()):
            if use_enriched and topic_id in self._enriched_reps:
                # Use enriched representation
                enr = self._enriched_reps[topic_id]
                
                # Combine keywords: c-TF-IDF (5) + KeyBERT (3) + MMR (3)
                base_kw = keywords[:5]
                keybert_kw = enr.get('keybert', [])[:3]
                mmr_kw = enr.get('mmr', [])[:3]
                
                # Deduplicate while preserving order
                all_kw = base_kw.copy()
                for kw in keybert_kw + mmr_kw:
                    if kw and kw not in all_kw:
                        all_kw.append(kw)
                
                keywords_str = ", ".join(all_kw[:8])
                
                # Add one example tweet if available (truncated)
                tweets = enr.get('tweets', [])
                if tweets and len(tweets) > 0:
                    example = tweets[0][:100] + "..." if len(tweets[0]) > 100 else tweets[0]
                    topic_list.append(f"{topic_id}: {keywords_str}\n   Example: \"{example}\"")
                else:
                    topic_list.append(f"{topic_id}: {keywords_str}")
            else:
                # Fallback to basic representation (top 5 keywords)
                keywords_str = ", ".join(keywords[:5])
                topic_list.append(f"{topic_id}: {keywords_str}")
            
        topics_text = "\n".join(topic_list)
        
        # Enhanced prompt with context
        if use_enriched:
            prompt = f"""Below are topics with keywords and example tweets. Which two topics are most similar and should be merged? Reply with only the two topic numbers.

{topics_text}

Most similar pair:"""
        else:
            # Ultra-minimal prompt (fallback)
            prompt = f"""Which two topics are most similar? Reply with only the two topic numbers.

{topics_text}

Answer:"""
        
        return prompt
        
    def parse_merge_decision(self, response: str) -> Tuple[int, int]:
        """Parse LLM response to extract topic IDs"""
        import re
        
        # query_llm now returns clean "X, Y" format
        numbers = re.findall(r'\d+', response)
        if len(numbers) >= 2:
            return int(numbers[0]), int(numbers[1])
            
        raise ValueError(f"Could not parse topic IDs from response: {response}")
        
    def query_llm(self, model, tokenizer, prompt: str, max_retries: int = 2) -> str:
        """Query LLM with retry logic - OPTIMIZED for Qwen3 - FOR TOPIC MERGING (returns numbers)"""
        import re
        
        for attempt in range(max_retries):
            try:
                # Use chat format for Qwen3 - DISABLE THINKING MODE with /no_think
                messages = [{"role": "user", "content": prompt + " /no_think"}]
                
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False  # Disable thinking mode for Qwen3
                )
                
                inputs = tokenizer(text, return_tensors="pt").to(model.device)
                input_length = inputs['input_ids'].shape[1]
                
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=20,
                        do_sample=False,  # Greedy decoding - fastest
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                
                # CRITICAL: Only decode NEW tokens (after input)
                new_tokens = outputs[0][input_length:]
                response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                
                # Remove any thinking tags that might still appear
                response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
                response = re.sub(r'<think>.*', '', response, flags=re.DOTALL)  # Unclosed think tag
                
                # Clean up response - remove any remaining prompt artifacts
                response = response.replace("Most similar pair", "").replace("just 2 numbers", "")
                response = response.replace("(", "").replace(")", "").replace(":", "").strip()
                
                # Extract first two numbers found
                numbers = re.findall(r'\d+', response)
                if len(numbers) >= 2:
                    return f"{numbers[0]}, {numbers[1]}"
                
                # If only got one number or none, raise to trigger retry/fallback
                raise ValueError(f"Not enough numbers in response: '{response[:100]}'")
                
            except Exception as e:
                self.logger.warning(f"LLM query attempt {attempt + 1} failed: {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(1)
    
    def query_llm_for_label(self, model, tokenizer, prompt: str, max_retries: int = 3) -> str:
        """Query LLM for topic labeling - Returns TEXT, not numbers"""
        import re
        
        for attempt in range(max_retries):
            try:
                # Use chat format for Qwen3 - DISABLE THINKING MODE
                messages = [{"role": "user", "content": prompt + " /no_think"}]
                
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False
                )
                
                inputs = tokenizer(text, return_tensors="pt").to(model.device)
                input_length = inputs['input_ids'].shape[1]
                
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=30,  # Slightly longer for labels
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                
                # Only decode new tokens
                new_tokens = outputs[0][input_length:]
                response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                
                # Remove thinking tags
                response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
                response = re.sub(r'<think>.*', '', response, flags=re.DOTALL)
                
                # Clean up response
                response = response.strip().strip('"').strip("'").strip()
                response = response.split('\n')[0]  # First line only
                
                # Return the text label (no number validation!)
                if len(response) > 0:
                    return response
                
                raise ValueError(f"Empty response from LLM")
                
            except Exception as e:
                self.logger.warning(f"LLM label query attempt {attempt + 1} failed: {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(1)
                
    def log_merge(self, iteration: int, topic_a: int, topic_b: int, reason: str, 
                  merge_time: float, topics_remaining: int):
        """Log merge to history file (append-only JSONL)"""
        merge_record = {
            "iter": iteration,
            "merged": [topic_a, topic_b],
            "into": topic_a,  # Convention: merge into first topic
            "reason": reason,
            "time": round(merge_time, 2),
            "topics_left": topics_remaining,
            "timestamp": datetime.now().isoformat(),
        }
        
        self.merge_history.append(merge_record)
        
        # Append to JSONL file
        history_file = self.output_dir / "results" / "merge_history.jsonl"
        with open(history_file, 'a') as f:
            f.write(json.dumps(merge_record) + '\n')
            
    def reduce_topics(self, documents: List[str], num_gpus: int = 4):
        """Main topic reduction loop"""
        
        # Load models
        llm_model, tokenizer = self.load_llm(num_gpus)
        
        # Check for resume
        checkpoint = self.find_latest_checkpoint()
        
        if checkpoint:
            self.logger.info(f"📥 Resuming from iteration {checkpoint['iteration']}")
            # Load model from checkpoint
            model_path = self.find_model_checkpoint_at(checkpoint['topics_remaining'])
            if model_path:
                topic_model = BERTopic.load(model_path)
            else:
                topic_model = self.load_bertopic_model()
            start_iteration = checkpoint['iteration'] + 1
        else:
            self.logger.info("🆕 Starting fresh reduction")
            topic_model = self.load_bertopic_model()
            start_iteration = 1
        
        # CRITICAL: Validate topics_ length matches documents
        n_docs = len(documents)
        n_topics = len(topic_model.topics_) if topic_model.topics_ is not None else 0
        if n_topics != n_docs:
            self.logger.warning(f"⚠️ Topic assignments ({n_topics:,}) != documents ({n_docs:,})")
            if n_topics == 0:
                self.logger.error("❌ topics_ is empty! Loading from original model...")
                # Try loading from original input model
                original_model = self.load_bertopic_model()
                topic_model.topics_ = original_model.topics_
                n_topics = len(topic_model.topics_)
                self.logger.info(f"✓ Restored topics_ from original model: {n_topics:,} assignments")
            else:
                self.logger.error(f"❌ Cannot proceed: topics_={n_topics}, documents={n_docs}")
                raise ValueError(f"Topic assignments ({n_topics}) don't match documents ({n_docs})")
            
        # Get initial state
        current_topics = len(topic_model.get_topics()) - 1  # Exclude -1
        total_merges = current_topics - self.target_topics
        
        self.logger.info(f"")
        self.logger.info(f"{'='*70}")
        self.logger.info(f"  Initial topics: {current_topics}")
        self.logger.info(f"  Target topics: {self.target_topics}")
        self.logger.info(f"  Merges needed: {total_merges}")
        self.logger.info(f"  Starting from iteration: {start_iteration}")
        self.logger.info(f"{'='*70}")
        self.logger.info(f"")
        
        # Progress bar
        progress = tqdm(
            total=total_merges,
            initial=start_iteration - 1,
            desc="Topic Reduction",
            unit="merge"
        )
        
        iteration = start_iteration
        consecutive_fallbacks = 0  # Track fallback usage
        
        # ETA tracking
        merge_times = []  # Rolling window of merge times
        loop_start_time = time.time()
        
        while current_topics > self.target_topics:
            merge_start = time.time()
            
            # Extract representations
            topic_representations = self.extract_topic_representations(topic_model)
            
            # Create prompt (this also sets self._last_sampled_ids)
            prompt = self.create_merge_prompt(topic_representations)
            
            # Query LLM with fallback
            use_fallback = False
            try:
                response = self.query_llm(llm_model, tokenizer, prompt)
                topic_a, topic_b = self.parse_merge_decision(response)
                
                # Validate topics exist in the SAMPLED set
                sampled_ids = getattr(self, '_last_sampled_ids', set(topic_representations.keys()))
                if topic_a not in sampled_ids or topic_b not in sampled_ids:
                    self.logger.warning(f"Topics {topic_a}, {topic_b} not in sampled set. Using fallback.")
                    use_fallback = True
                elif topic_a == topic_b:
                    self.logger.warning(f"Same topic suggested twice: {topic_a}. Using fallback.")
                    use_fallback = True
                else:
                    consecutive_fallbacks = 0  # Reset on success
                    
            except Exception as e:
                self.logger.debug(f"LLM failed: {e}")
                use_fallback = True
            
            # Use embedding-based fallback if LLM failed
            if use_fallback:
                topic_a, topic_b = self.fallback_merge_selection(topic_model)
                response = "Fallback: embedding similarity"
                consecutive_fallbacks += 1
                
            # Perform merge WITHOUT c-TF-IDF recalculation (optimization!)
            # We only need final topic representations, not intermediate ones
            # Just update topic assignments: merge topic_a into topic_b
            old_topics = topic_model.topics_.copy()
            topic_model.topics_ = [topic_b if t == topic_a else t for t in topic_model.topics_]
            
            # Update topic info (remove merged topic from get_topics())
            topics_dict = topic_model.get_topics()
            if topic_a in topics_dict:
                del topics_dict[topic_a]
            # Store back (BERTopic uses internal _topics attribute)
            topic_model.topic_representations_ = topics_dict
            
            merge_time = time.time() - merge_start
            current_topics = len(topic_model.get_topics()) - 1
            
            # Log merge
            self.log_merge(iteration, topic_a, topic_b, response, merge_time, current_topics)
            
            # ETA calculation
            merge_times.append(merge_time)
            if len(merge_times) > 50:  # Keep last 50 for rolling average
                merge_times.pop(0)
            
            avg_time = sum(merge_times) / len(merge_times)
            remaining_merges = current_topics - self.target_topics
            eta_seconds = avg_time * remaining_merges
            
            # Format ETA
            eta_hours = int(eta_seconds // 3600)
            eta_mins = int((eta_seconds % 3600) // 60)
            eta_str = f"{eta_hours}h{eta_mins:02d}m" if eta_hours > 0 else f"{eta_mins}m"
            
            # Update progress with ETA
            progress.set_postfix({
                "topics": current_topics,
                "last": f"{topic_a}+{topic_b}",
                "avg": f"{avg_time:.1f}s",
                "ETA": eta_str
            })
            progress.update(1)
            
            # Log ETA every 50 iterations
            if iteration % 50 == 0:
                elapsed = time.time() - loop_start_time
                elapsed_mins = elapsed / 60
                self.logger.info(f"  📊 Progress: {iteration} merges done, {remaining_merges} remaining | "
                               f"Avg: {avg_time:.1f}s/merge | ETA: {eta_str} | Elapsed: {elapsed_mins:.1f}min")
            
            # Checkpoints
            if iteration % self.checkpoint_interval_micro == 0:
                self.save_micro_checkpoint(iteration, current_topics, [topic_a, topic_b])
                
            if iteration % self.checkpoint_interval_model == 0:
                self.save_model_checkpoint(topic_model, current_topics)
                
            # Skip evaluation checkpoints during merging (keywords are outdated)
            # We'll do a full evaluation at the end after updating c-TF-IDF
            # if iteration % self.checkpoint_interval_eval == 0:
            #     self.save_evaluation_checkpoint(topic_model, current_topics, documents)
                
            iteration += 1
            
        progress.close()
        
        # Recalculate c-TF-IDF for final topics (optimization: only once at the end!)
        self.logger.info("")
        self.logger.info("📊 Recalculating c-TF-IDF for final topics...")
        
        # Validate lengths match
        n_docs = len(documents)
        n_topics = len(topic_model.topics_)
        self.logger.info(f"  Documents: {n_docs:,}, Topic assignments: {n_topics:,}")
        
        if n_docs != n_topics:
            self.logger.error(f"❌ Length mismatch! Documents: {n_docs:,}, Topics: {n_topics:,}")
            # Try to recover by checking if topics_ was truncated
            if n_topics < n_docs:
                self.logger.warning("Topics array is shorter - this shouldn't happen!")
                self.logger.warning("Attempting recovery using original topics from model file...")
                # Load fresh model and replay merges
                raise ValueError(f"Cannot recover: topics array ({n_topics}) < documents ({n_docs})")
            else:
                # Topics array is longer - truncate documents if they match original
                self.logger.warning(f"Topics array longer than documents - unexpected state")
                raise ValueError(f"Topics array ({n_topics}) > documents ({n_docs})")
        
        topic_model.update_topics(documents, n_gram_range=(1, 1))
        self.logger.info("✓ c-TF-IDF updated")
        
        # Now evaluate with proper keywords
        self.logger.info("")
        self.logger.info("📊 Evaluating final topics...")
        self.save_evaluation_checkpoint(topic_model, current_topics, documents)
        
        # Save final model
        self.logger.info(f"")
        self.logger.info(f"✅ Reduction complete! Final topics: {current_topics}")
        self.save_final_results(topic_model, documents, model=llm_model, tokenizer=tokenizer)
        
        return topic_model
        
    def fallback_merge_selection(self, topic_model: BERTopic) -> Tuple[int, int]:
        """Fallback: select topics to merge based on embedding similarity
        
        Uses topic embeddings to find the most similar pair of topics.
        More reliable than LLM but less semantically nuanced.
        """
        from sklearn.metrics.pairwise import cosine_similarity
        
        # Get valid topic IDs (excluding -1 outlier)
        valid_topics = sorted([t for t in topic_model.get_topics().keys() if t != -1])
        
        if len(valid_topics) < 2:
            raise ValueError("Not enough topics to merge")
        
        # Get topic embeddings if available
        topic_embeddings = topic_model.topic_embeddings_
        
        if topic_embeddings is None or len(topic_embeddings) == 0:
            # No embeddings - just return first two topics
            self.logger.warning("No topic embeddings available, using first two topics")
            return valid_topics[0], valid_topics[1]
        
        # BERTopic stores embeddings with index 0 = topic -1 (outlier)
        # So topic N has embedding at index N+1
        try:
            # Get embeddings for valid topics only
            topic_to_idx = {t: i+1 for i, t in enumerate(sorted(topic_model.get_topics().keys()))}
            
            # Filter to valid topics that have embeddings
            valid_with_emb = [t for t in valid_topics if topic_to_idx.get(t, -1) < len(topic_embeddings)]
            
            if len(valid_with_emb) < 2:
                return valid_topics[0], valid_topics[1]
            
            # Get embedding indices
            indices = [topic_to_idx[t] for t in valid_with_emb]
            embeddings = topic_embeddings[indices]
            
            # Compute similarity
            similarity = cosine_similarity(embeddings)
            np.fill_diagonal(similarity, -np.inf)  # Exclude self-similarity
            
            # Find most similar pair
            max_idx = np.argmax(similarity)
            i, j = np.unravel_index(max_idx, similarity.shape)
            
            topic_a = valid_with_emb[i]
            topic_b = valid_with_emb[j]
            
            return topic_a, topic_b
            
        except Exception as e:
            self.logger.warning(f"Embedding similarity failed: {e}. Using first two topics.")
            return valid_topics[0], valid_topics[1]
        
    def generate_topic_labels(self, topic_model: BERTopic, model, tokenizer) -> Dict[int, str]:
        """Generate LLM-based interpretable labels for each final topic
        
        Returns dict of topic_id -> label string
        """
        self.logger.info("")
        self.logger.info("🏷️  Generating LLM topic labels...")
        
        # Words to filter from keywords (noise)
        noise_words = {
            'http', 'https', 'www', 'com', 'org', 'user', 'amp', 'rt', 'via',
            'climate', 'climatechange', 'globalwarming', 'change', 'global',
            'the', 'and', 'for', 'this', 'that', 'with', 'from', 'are', 'was'
        }
        
        topics = topic_model.get_topics()
        labels = {}
        
        for topic_id, words in tqdm(topics.items(), desc="Labeling topics"):
            if topic_id == -1:  # Skip outliers
                labels[-1] = "Outliers/Noise"
                continue
            
            # Get c-TF-IDF keywords
            raw_keywords = [word for word, score in words[:15]]
            
            # Build comprehensive keyword representation from 3 sources
            ctfidf_kw = raw_keywords[:10]
            keybert_kw = []
            mmr_kw = []
            example_tweets = []
            
            # Get enriched info if available
            if self._enriched_reps and topic_id in self._enriched_reps:
                import re
                enr = self._enriched_reps[topic_id]
                keybert_kw = enr.get('keybert', [])[:10]
                mmr_kw = enr.get('mmr', [])[:10]
                
                # Get up to 3 example tweets
                tweets = enr.get('tweets', [])
                for tweet in tweets[:3]:
                    # Clean the tweet - remove URLs and mentions
                    cleaned = re.sub(r'http\S+', '', tweet)
                    cleaned = re.sub(r'@\w+', '@user', cleaned)
                    cleaned = cleaned.strip()[:150]
                    if len(cleaned) > 20:
                        example_tweets.append(cleaned)
            
            # COMBINE AND CLEAN all keywords before sending to LLM
            all_keywords = ctfidf_kw + keybert_kw + mmr_kw
            
            # Extended noise patterns to filter
            noise_patterns = [
                'http', 'https', 'www', 'com', 'org', 'user', 'amp', 'rt', 'via',
                'climate', 'climatechange', 'globalwarming', 'change', 'global',
                'the', 'and', 'for', 'this', 'that', 'with', 'from', 'are', 'was',
                'grey', '2deg', 'deg', 'twitter', 'tweet'
            ]
            
            # Clean and filter keywords
            cleaned_keywords = []
            seen = set()
            for kw in all_keywords:
                kw_lower = kw.lower().strip()
                
                # Skip if already seen (deduplicate)
                if kw_lower in seen:
                    continue
                
                # Skip if matches noise pattern
                if any(noise in kw_lower for noise in noise_patterns):
                    continue
                
                # Skip if too short
                if len(kw) <= 2:
                    continue
                
                # Skip if looks like username (long lowercase, no spaces)
                if len(kw) > 12 and kw.islower() and ' ' not in kw:
                    continue
                
                # Skip if contains random characters (likely URL fragment)
                if any(c in kw for c in ['/', '\\', '?', '=', '&']):
                    continue
                
                seen.add(kw_lower)
                cleaned_keywords.append(kw)
            
            # Take top 15 cleaned keywords
            final_keywords = cleaned_keywords[:15]
            
            # Create improved labeling prompt with 3 keyword sources + few-shot examples
            if example_tweets:
                # Format keywords as shown in user's example
                prompt = f"""Generate a 2-4 word topic label for climate-related Twitter data.

Example 1:
Keywords: ['solar', 'panels', 'renewable', 'energy', 'grid']
Tweets: ['New solar panel installations hit record high this quarter...', 'Government announces subsidies for rooftop solar systems...', 'Community solar projects gaining momentum in rural areas...']
Label: Solar Panel Adoption

Example 2:
Keywords: ['floods', 'coastal', 'rising', 'sea', 'damage']
Tweets: ['Coastal flooding destroys homes in Miami Beach area...', 'Sea level rise threatens Pacific island nations...', 'New seawall construction begins after devastating floods...']
Label: Coastal Flood Risks

Example 3:
Keywords: ['meat', 'emissions', 'cattle', 'agriculture', 'methane']
Tweets: ['Study shows beef production creates 20x more emissions than beans...', 'Farmers adopting new feed to reduce cattle methane...', 'Plant-based alternatives growing in supermarket shelves...']
Label: Livestock Carbon Footprint

Now generate a label for:
Keywords: {repr(final_keywords)}
Tweets: {repr(example_tweets)}

Rules:
- Output ONLY the label (2-4 words)
- Title case, no hashtags/URLs/numbers
- Be specific (e.g., "Arctic Ice Melting" not "Climate Change")

Label:"""
            else:
                # Fallback when no tweets available - use combined keywords
                prompt = f"""Generate a 2-4 word topic label for climate-related Twitter data.

Example 1:
Keywords: ['solar', 'panels', 'renewable', 'energy', 'grid']
Label: Solar Panel Adoption

Example 2:
Keywords: ['floods', 'coastal', 'rising', 'sea', 'damage']
Label: Coastal Flood Risks

Example 3:
Keywords: ['meat', 'emissions', 'cattle', 'agriculture', 'methane']
Label: Livestock Carbon Footprint

Now generate a label for:
Keywords: {repr(final_keywords)}

Rules:
- Output ONLY the label (2-4 words)
- Title case, no hashtags/URLs/numbers
- Be specific (e.g., "Arctic Ice Melting" not "Climate Change")

Label:"""
            
            try:
                response = self.query_llm_for_label(model, tokenizer, prompt, max_retries=3)
                # Clean up the response
                label = response.strip().strip('"').strip("'").strip()
                
                # Additional cleaning
                label = label.split('\n')[0]  # Take first line only
                label = label.replace('#', '').replace('http', '').strip()
                
                # Capitalize properly
                label = ' '.join(word.capitalize() for word in label.split())
                
                labels[topic_id] = label
            except Exception as e:
                self.logger.warning(f"Failed to label topic {topic_id}: {e}")
                # Simple fallback - just use topic ID (no nonsense keyword concatenation)
                labels[topic_id] = f"Topic_{topic_id}"
        
        self.logger.info(f"✓ Generated labels for {len(labels)} topics")
        return labels
        
    def save_final_results(self, topic_model: BERTopic, documents: List[str], model=None, tokenizer=None):
        """Save final reduced model and results"""
        self.logger.info("Saving final results...")
        
        # Generate LLM labels if model/tokenizer provided
        llm_labels = {}
        if model is not None and tokenizer is not None:
            llm_labels = self.generate_topic_labels(topic_model, model, tokenizer)
        
        # Save model
        model_path = self.output_dir / "model" / "bertopic_model"
        topic_model.save(str(model_path), serialization="safetensors", save_ctfidf=True)
        
        # Save topic info with LLM labels
        topic_info = topic_model.get_topic_info()
        if llm_labels:
            topic_info['LLM_Label'] = topic_info['Topic'].map(llm_labels)
        topic_info.to_csv(self.output_dir / "results" / "topic_info_final.csv", index=False)
        
        # Save document topics
        doc_topics = pd.DataFrame({
            "Document": range(len(documents)),
            "Topic": topic_model.topics_
        })
        doc_topics.to_csv(self.output_dir / "results" / "document_topics.csv", index=False)
        
        # Save LLM labels separately with metadata note
        if llm_labels:
            labels_df = pd.DataFrame([
                {"Topic": tid, "LLM_Label": label} 
                for tid, label in sorted(llm_labels.items())
            ])
            labels_df.to_csv(self.output_dir / "results" / "topic_labels_llm.csv", index=False)
            
            # Save note about LLM labels
            with open(self.output_dir / "results" / "topic_labels_note.txt", 'w') as f:
                f.write("Topic labels were generated by an LLM to enhance interpretability.\n")
                f.write(f"Model used: {self.model_name}\n")
                f.write(f"Generated at: {datetime.now().isoformat()}\n")
        
        # Save metrics history
        metrics_df = pd.DataFrame(self.metrics_history)
        metrics_df.to_csv(self.output_dir / "evaluation" / "metrics_over_time.csv", index=False)
        
        # Save metadata
        metadata = {
            "model_name": self.model_name,
            "target_topics": self.target_topics,
            "final_topics": len(topic_model.get_topics()) - 1,
            "representation_type": self.representation_type,
            "total_merges": len(self.merge_history),
            "total_time_seconds": sum(m['time'] for m in self.merge_history),
            "llm_labels_generated": bool(llm_labels),
            "note": "Topic labels were generated by an LLM to enhance interpretability." if llm_labels else None,
            "timestamp": datetime.now().isoformat(),
        }
        
        with open(self.output_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
            
        self.logger.info(f"✓ Final model saved to {model_path}")
        self.logger.info(f"✓ Results saved to {self.output_dir / 'results'}")
        if llm_labels:
            self.logger.info(f"✓ LLM topic labels saved to {self.output_dir / 'results' / 'topic_labels_llm.csv'}")


def main():
    parser = argparse.ArgumentParser(description="LLM-Assisted Topic Reduction for BERTopic")
    parser.add_argument("--input-model", required=True, help="Path to input BERTopic model")
    parser.add_argument("--documents", required=True, help="Path to documents CSV")
    parser.add_argument("--text-column", default="text", help="Column name for text")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--model-name", default="Qwen/Qwen3-30B-A3B", help="LLM model name")
    parser.add_argument("--target-topics", type=int, default=50, help="Target number of topics")
    parser.add_argument("--representation-type", default="top10_keywords", 
                       choices=["top10_keywords", "llm_labels"])
    parser.add_argument("--topic-info", default=None, 
                       help="Path to enriched topic_info.csv with KeyBERT_Cleaned, MMR_Cleaned, Representative_Tweets")
    parser.add_argument("--num-gpus", type=int, default=4, help="Number of GPUs for tensor parallelism")
    parser.add_argument("--checkpoint-micro", type=int, default=10, help="Micro checkpoint interval")
    parser.add_argument("--checkpoint-model", type=int, default=50, help="Model checkpoint interval")
    parser.add_argument("--checkpoint-eval", type=int, default=100, help="Evaluation checkpoint interval")
    
    args = parser.parse_args()
    
    # Load documents
    print(f"Loading documents from {args.documents}...")
    df = pd.read_csv(args.documents)
    documents = df[args.text_column].tolist()
    print(f"✓ Loaded {len(documents):,} documents")
    
    # Report enriched topic info
    if args.topic_info:
        print(f"✓ Using enriched topic info from {args.topic_info}")
    
    # Initialize manager
    manager = TopicReductionManager(
        input_model_path=args.input_model,
        output_dir=args.output_dir,
        model_name=args.model_name,
        target_topics=args.target_topics,
        representation_type=args.representation_type,
        checkpoint_interval_micro=args.checkpoint_micro,
        checkpoint_interval_model=args.checkpoint_model,
        checkpoint_interval_eval=args.checkpoint_eval,
        topic_info_path=args.topic_info,
    )
    
    # Run reduction
    manager.reduce_topics(documents, num_gpus=args.num_gpus)
    
    print("\n🎉 Topic reduction completed successfully!")


if __name__ == "__main__":
    main()
