#!/usr/bin/env python3
"""
Hybrid Topic Reduction: BERTopic Native + LLM Refinement

Two-stage approach:
1. BERTopic reduce_topics(): 2255 → 200 topics (fast, embedding-based)
2. LLM-assisted merging: 200 → 50-80 topics (semantic, LLM reasoning)

This combines the efficiency of BERTopic's hierarchical clustering
with the semantic nuance of LLM-guided merging for the final stage.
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
from sentence_transformers import SentenceTransformer
import logging


class HybridTopicReduction:
    """Two-stage topic reduction: BERTopic native + LLM refinement"""
    
    def __init__(
        self,
        input_model_path: str,
        output_dir: str,
        stage1_target: int = 200,      # BERTopic native target
        stage2_target: int = 60,        # LLM refinement target (50-80)
        model_name: str = "Qwen/Qwen3-30B-A3B",
        topic_info_path: str = None,
        max_topic_share: float = 0.20,  # Max 20% of docs in one topic
    ):
        self.input_model_path = input_model_path
        self.output_dir = Path(output_dir)
        self.stage1_target = stage1_target
        self.stage2_target = stage2_target
        self.model_name = model_name
        self.topic_info_path = topic_info_path
        self.max_topic_share = max_topic_share
        
        # Create directories
        self.setup_directories()
        self.setup_logging()
        
        # Tracking
        self.merge_history = []
        self._enriched_reps = None
        self._topic_sizes = {}  # Cache topic sizes
        
    def setup_directories(self):
        """Create output directory structure"""
        dirs = [
            self.output_dir,
            self.output_dir / "stage1_bertopic",
            self.output_dir / "stage2_llm",
            self.output_dir / "model",
            self.output_dir / "results",
            self.output_dir / "logs",
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
            
    def setup_logging(self):
        """Setup logging configuration"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = self.output_dir / "logs" / f"hybrid_reduction_{timestamp}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def load_bertopic_model(self) -> BERTopic:
        """Load BERTopic model with all existing embeddings"""
        self.logger.info(f"Loading BERTopic model from {self.input_model_path}...")
        
        model_path = Path(self.input_model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model directory not found: {model_path}")
        
        if not (model_path / "topics.json").exists():
            raise FileNotFoundError(f"Invalid BERTopic model: {model_path}")
        
        # Load embedding model
        embedding_model = SentenceTransformer("BAAI/bge-base-en-v1.5")
        
        # Load BERTopic (workaround for path validation bug)
        original_dir = os.getcwd()
        os.chdir(model_path)
        try:
            topic_model = BERTopic.load(".", embedding_model=embedding_model)
        finally:
            os.chdir(original_dir)
        
        num_topics = len(topic_model.get_topics()) - 1
        self.logger.info(f"✓ Loaded BERTopic model: {num_topics} topics")
        return topic_model
    
    def load_llm(self, num_gpus: int = 1):
        """Load Qwen3-30B-A3B for stage 2"""
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        import math
        
        available = torch.cuda.device_count()
        if available == 0:
            raise RuntimeError("No CUDA devices found")
        
        num_gpus = min(num_gpus, available)
        
        self.logger.info(f"Loading {self.model_name} with {num_gpus} GPU(s)...")
        
        # 4-bit quantization
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        
        # Memory config
        max_memory = {}
        for i in range(num_gpus):
            total_gb = torch.cuda.get_device_properties(i).total_memory / (1024**3)
            usable_gb = max(1.0, math.floor(total_gb - 2.0))
            max_memory[i] = f"{int(usable_gb)}GB"
        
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
        
        self.logger.info("✓ LLM loaded successfully")
        return model, tokenizer
    
    # ==================== STAGE 1: BERTopic Native ====================
    
    def stage1_bertopic_reduction(self, topic_model: BERTopic, documents: List[str]) -> BERTopic:
        """
        Stage 1: Use BERTopic's native reduce_topics() method
        Fast hierarchical clustering based on c-TF-IDF similarity
        """
        self.logger.info("")
        self.logger.info("=" * 70)
        self.logger.info("  STAGE 1: BERTopic Native Reduction")
        self.logger.info("=" * 70)
        
        initial_topics = len(topic_model.get_topics()) - 1
        self.logger.info(f"  Initial topics: {initial_topics}")
        self.logger.info(f"  Target topics: {self.stage1_target}")
        
        start_time = time.time()
        
        # Use BERTopic's built-in reduce_topics
        topic_model.reduce_topics(documents, nr_topics=self.stage1_target)
        
        elapsed = time.time() - start_time
        final_topics = len(topic_model.get_topics()) - 1
        
        self.logger.info(f"")
        self.logger.info(f"✓ Stage 1 complete in {elapsed:.1f}s")
        self.logger.info(f"  Topics reduced: {initial_topics} → {final_topics}")
        
        # Save stage 1 checkpoint
        stage1_path = self.output_dir / "stage1_bertopic" / "model"
        topic_model.save(str(stage1_path), serialization="safetensors", save_ctfidf=True)
        self.logger.info(f"✓ Stage 1 model saved to {stage1_path}")
        
        # Save stage 1 topic info
        topic_info = topic_model.get_topic_info()
        topic_info.to_csv(self.output_dir / "stage1_bertopic" / "topic_info.csv", index=False)
        
        # Check for dominant topics after stage 1
        self._check_topic_dominance(topic_model, "Stage 1")
        
        return topic_model
    
    def _get_topic_sizes(self, topic_model: BERTopic) -> Dict[int, int]:
        """Get the number of documents assigned to each topic"""
        from collections import Counter
        return Counter(topic_model.topics_)
    
    def _check_topic_dominance(self, topic_model: BERTopic, stage_name: str):
        """Log warning if any topic exceeds max_topic_share threshold"""
        sizes = self._get_topic_sizes(topic_model)
        total_docs = sum(sizes.values())
        
        for topic_id, count in sizes.items():
            if topic_id == -1:
                continue
            share = count / total_docs
            if share > self.max_topic_share:
                self.logger.warning(
                    f"⚠️ {stage_name}: Topic {topic_id} has {share:.1%} of docs "
                    f"({count:,}/{total_docs:,}) - exceeds {self.max_topic_share:.0%} threshold"
                )
    
    def _would_exceed_threshold(self, topic_model: BERTopic, topic_a: int, topic_b: int) -> bool:
        """Check if merging topic_a into topic_b would exceed max_topic_share"""
        sizes = self._get_topic_sizes(topic_model)
        total_docs = sum(sizes.values())
        
        # After merge, all docs from topic_a go to topic_b
        combined_size = sizes.get(topic_a, 0) + sizes.get(topic_b, 0)
        combined_share = combined_size / total_docs
        
        return combined_share > self.max_topic_share
    
    # ==================== STAGE 2: LLM Refinement ====================
    
    def load_enriched_representations(self) -> Dict[int, Dict]:
        """Load enriched representations from topic_info CSV"""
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
    
    def create_merge_prompt(self, topic_representations: Dict[int, List[str]]) -> str:
        """Create prompt for LLM to identify most similar topics
        
        Since we have ~200 topics after stage 1, all fit in context!
        """
        topic_list = []
        for topic_id, keywords in sorted(topic_representations.items()):
            keywords_str = ", ".join(keywords[:8])
            topic_list.append(f"{topic_id}: {keywords_str}")
            
        topics_text = "\n".join(topic_list)
        
        prompt = f"""Below are {len(topic_representations)} topics with their keywords. 
Identify the two MOST SIMILAR topics that should be merged.
Reply with only the two topic numbers, nothing else.

{topics_text}

Most similar pair (just 2 numbers):"""
        
        return prompt
    
    def query_llm(self, model, tokenizer, prompt: str, max_retries: int = 2) -> str:
        """Query LLM for merge decision"""
        import re
        
        for attempt in range(max_retries):
            try:
                # Use chat format with thinking disabled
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
                        max_new_tokens=20,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                
                new_tokens = outputs[0][input_length:]
                response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                
                # Clean response
                response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
                response = re.sub(r'<think>.*', '', response, flags=re.DOTALL)
                
                # Extract numbers
                numbers = re.findall(r'\d+', response)
                if len(numbers) >= 2:
                    return f"{numbers[0]}, {numbers[1]}"
                
                raise ValueError(f"Not enough numbers in response: '{response[:100]}'")
                
            except Exception as e:
                self.logger.warning(f"LLM query attempt {attempt + 1} failed: {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(1)
    
    def fallback_merge_selection(self, topic_model: BERTopic) -> Tuple[int, int]:
        """Fallback: select topics based on embedding similarity"""
        from sklearn.metrics.pairwise import cosine_similarity
        
        valid_topics = sorted([t for t in topic_model.get_topics().keys() if t != -1])
        
        if len(valid_topics) < 2:
            raise ValueError("Not enough topics to merge")
        
        topic_embeddings = topic_model.topic_embeddings_
        
        if topic_embeddings is None or len(topic_embeddings) == 0:
            return valid_topics[0], valid_topics[1]
        
        try:
            topic_to_idx = {t: i+1 for i, t in enumerate(sorted(topic_model.get_topics().keys()))}
            valid_with_emb = [t for t in valid_topics if topic_to_idx.get(t, -1) < len(topic_embeddings)]
            
            if len(valid_with_emb) < 2:
                return valid_topics[0], valid_topics[1]
            
            indices = [topic_to_idx[t] for t in valid_with_emb]
            embeddings = topic_embeddings[indices]
            
            similarity = cosine_similarity(embeddings)
            np.fill_diagonal(similarity, -np.inf)
            
            max_idx = np.argmax(similarity)
            i, j = np.unravel_index(max_idx, similarity.shape)
            
            return valid_with_emb[i], valid_with_emb[j]
            
        except Exception as e:
            self.logger.warning(f"Embedding similarity failed: {e}")
            return valid_topics[0], valid_topics[1]
    
    def fallback_merge_selection_with_size_check(self, topic_model: BERTopic) -> Tuple[int, int]:
        """Fallback: select topics based on embedding similarity, respecting size threshold
        
        Iterates through similarity pairs and skips any that would exceed max_topic_share.
        """
        from sklearn.metrics.pairwise import cosine_similarity
        
        valid_topics = sorted([t for t in topic_model.get_topics().keys() if t != -1])
        
        if len(valid_topics) < 2:
            raise ValueError("Not enough topics to merge")
        
        topic_embeddings = topic_model.topic_embeddings_
        
        if topic_embeddings is None or len(topic_embeddings) == 0:
            # No embeddings - find pair under threshold
            for i, t1 in enumerate(valid_topics):
                for t2 in valid_topics[i+1:]:
                    if not self._would_exceed_threshold(topic_model, t1, t2):
                        return t1, t2
            # All pairs exceed threshold - return smallest two
            sizes = self._get_topic_sizes(topic_model)
            sorted_by_size = sorted(valid_topics, key=lambda t: sizes.get(t, 0))
            return sorted_by_size[0], sorted_by_size[1]
        
        try:
            topic_to_idx = {t: i+1 for i, t in enumerate(sorted(topic_model.get_topics().keys()))}
            valid_with_emb = [t for t in valid_topics if topic_to_idx.get(t, -1) < len(topic_embeddings)]
            
            if len(valid_with_emb) < 2:
                return valid_topics[0], valid_topics[1]
            
            indices = [topic_to_idx[t] for t in valid_with_emb]
            embeddings = topic_embeddings[indices]
            
            similarity = cosine_similarity(embeddings)
            np.fill_diagonal(similarity, -np.inf)
            
            # Get all pairs sorted by similarity (descending)
            n = len(valid_with_emb)
            pairs_with_sim = []
            for i in range(n):
                for j in range(i+1, n):
                    pairs_with_sim.append((similarity[i, j], valid_with_emb[i], valid_with_emb[j]))
            
            pairs_with_sim.sort(reverse=True, key=lambda x: x[0])
            
            # Find first pair that doesn't exceed threshold
            for sim, t1, t2 in pairs_with_sim:
                if not self._would_exceed_threshold(topic_model, t1, t2):
                    return t1, t2
            
            # All pairs exceed - log warning and merge two smallest
            self.logger.warning(
                f"All similar pairs would exceed {self.max_topic_share:.0%} threshold! "
                f"Merging two smallest topics."
            )
            sizes = self._get_topic_sizes(topic_model)
            sorted_by_size = sorted(valid_with_emb, key=lambda t: sizes.get(t, 0))
            return sorted_by_size[0], sorted_by_size[1]
            
        except Exception as e:
            self.logger.warning(f"Embedding similarity with size check failed: {e}")
            return valid_topics[0], valid_topics[1]
    
    def stage2_llm_reduction(self, topic_model: BERTopic, documents: List[str], 
                             llm_model, tokenizer) -> BERTopic:
        """
        Stage 2: LLM-assisted topic merging for fine-grained semantic control
        
        Now with only ~200 topics, all fit in LLM context for better decisions
        """
        self.logger.info("")
        self.logger.info("=" * 70)
        self.logger.info("  STAGE 2: LLM-Assisted Refinement")
        self.logger.info("=" * 70)
        
        current_topics = len(topic_model.get_topics()) - 1
        total_merges = current_topics - self.stage2_target
        
        self.logger.info(f"  Current topics: {current_topics}")
        self.logger.info(f"  Target topics: {self.stage2_target}")
        self.logger.info(f"  Merges needed: {total_merges}")
        
        progress = tqdm(total=total_merges, desc="LLM Merging", unit="merge")
        
        iteration = 0
        merge_times = []
        
        while current_topics > self.stage2_target:
            merge_start = time.time()
            
            # Get topic representations
            topics = topic_model.get_topics()
            topic_representations = {}
            for topic_id, words in topics.items():
                if topic_id != -1:
                    topic_representations[topic_id] = [word for word, _ in words[:10]]
            
            # Create prompt (all topics fit in context now!)
            prompt = self.create_merge_prompt(topic_representations)
            
            # Query LLM
            use_fallback = False
            try:
                response = self.query_llm(llm_model, tokenizer, prompt)
                import re
                numbers = re.findall(r'\d+', response)
                topic_a, topic_b = int(numbers[0]), int(numbers[1])
                
                # Validate
                if topic_a not in topic_representations or topic_b not in topic_representations:
                    self.logger.warning(f"Invalid topics {topic_a}, {topic_b}. Using fallback.")
                    use_fallback = True
                elif topic_a == topic_b:
                    self.logger.warning(f"Same topic twice: {topic_a}. Using fallback.")
                    use_fallback = True
                elif self._would_exceed_threshold(topic_model, topic_a, topic_b):
                    self.logger.warning(
                        f"Merge {topic_a}+{topic_b} would exceed {self.max_topic_share:.0%} threshold. Using fallback."
                    )
                    use_fallback = True
                    
            except Exception as e:
                self.logger.debug(f"LLM failed: {e}")
                use_fallback = True
            
            if use_fallback:
                topic_a, topic_b = self.fallback_merge_selection_with_size_check(topic_model)
                response = "Fallback: embedding similarity (with size check)"
            
            # Merge topics using BERTopic's method
            topic_model.merge_topics(documents, [[topic_a, topic_b]])
            
            merge_time = time.time() - merge_start
            merge_times.append(merge_time)
            current_topics = len(topic_model.get_topics()) - 1
            
            # Log merge
            merge_record = {
                "iter": iteration,
                "merged": [topic_a, topic_b],
                "method": "llm" if not use_fallback else "fallback",
                "time": round(merge_time, 2),
                "topics_left": current_topics,
                "timestamp": datetime.now().isoformat(),
            }
            self.merge_history.append(merge_record)
            
            # Update progress
            avg_time = sum(merge_times) / len(merge_times)
            remaining = current_topics - self.stage2_target
            eta_seconds = avg_time * remaining
            eta_str = f"{int(eta_seconds // 60)}m{int(eta_seconds % 60):02d}s"
            
            progress.set_postfix({
                "topics": current_topics,
                "last": f"{topic_a}+{topic_b}",
                "ETA": eta_str
            })
            progress.update(1)
            
            iteration += 1
            
            # Checkpoint every 25 merges
            if iteration % 25 == 0:
                checkpoint_path = self.output_dir / "stage2_llm" / f"checkpoint_{current_topics}topics"
                topic_model.save(str(checkpoint_path), serialization="safetensors", save_ctfidf=True)
                self.logger.info(f"  → Checkpoint saved: {current_topics} topics")
        
        progress.close()
        
        self.logger.info("")
        self.logger.info(f"✓ Stage 2 complete!")
        self.logger.info(f"  Final topics: {current_topics}")
        self.logger.info(f"  Total LLM calls: {iteration}")
        
        # Save stage 2 merge history
        history_file = self.output_dir / "stage2_llm" / "merge_history.jsonl"
        with open(history_file, 'w') as f:
            for record in self.merge_history:
                f.write(json.dumps(record) + '\n')
        
        return topic_model
    
    # ==================== Topic Labeling ====================
    
    def generate_topic_labels(self, topic_model: BERTopic, model, tokenizer) -> Dict[int, str]:
        """Generate LLM-based interpretable labels for final topics"""
        import re
        
        self.logger.info("")
        self.logger.info("🏷️  Generating LLM topic labels...")
        
        topics = topic_model.get_topics()
        labels = {}
        
        for topic_id, words in tqdm(topics.items(), desc="Labeling topics"):
            if topic_id == -1:
                labels[-1] = "Outliers/Noise"
                continue
            
            keywords = [word for word, _ in words[:15]]
            
            # Filter noise words
            noise_patterns = [
                'http', 'https', 'www', 'com', 'user', 'amp', 'rt',
                'climate', 'climatechange', 'globalwarming', 'change', 'global'
            ]
            
            cleaned = []
            for kw in keywords:
                kw_lower = kw.lower()
                if not any(noise in kw_lower for noise in noise_patterns) and len(kw) > 2:
                    cleaned.append(kw)
            
            final_keywords = cleaned[:10]
            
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
                messages = [{"role": "user", "content": prompt + " /no_think"}]
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                inputs = tokenizer(text, return_tensors="pt").to(model.device)
                input_length = inputs['input_ids'].shape[1]
                
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=30,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                
                new_tokens = outputs[0][input_length:]
                response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                
                # Clean
                response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
                label = response.strip().strip('"').strip("'").split('\n')[0]
                label = ' '.join(word.capitalize() for word in label.split())
                
                labels[topic_id] = label
                
            except Exception as e:
                self.logger.warning(f"Failed to label topic {topic_id}: {e}")
                labels[topic_id] = f"Topic_{topic_id}"
        
        self.logger.info(f"✓ Generated labels for {len(labels)} topics")
        return labels
    
    # ==================== Main Pipeline ====================
    
    def run(self, documents: List[str], num_gpus: int = 1):
        """Run the full hybrid reduction pipeline"""
        
        self.logger.info("")
        self.logger.info("╔══════════════════════════════════════════════════════════════════╗")
        self.logger.info("║       Hybrid Topic Reduction: BERTopic + LLM                    ║")
        self.logger.info("╚══════════════════════════════════════════════════════════════════╝")
        self.logger.info("")
        
        # Load initial model
        topic_model = self.load_bertopic_model()
        initial_topics = len(topic_model.get_topics()) - 1
        
        # Stage 1: BERTopic native reduction
        topic_model = self.stage1_bertopic_reduction(topic_model, documents)
        
        # Load LLM for stage 2
        llm_model, tokenizer = self.load_llm(num_gpus)
        
        # Stage 2: LLM refinement
        topic_model = self.stage2_llm_reduction(topic_model, documents, llm_model, tokenizer)
        
        # Generate labels
        labels = self.generate_topic_labels(topic_model, llm_model, tokenizer)
        
        # Save final results
        self.save_final_results(topic_model, documents, labels)
        
        final_topics = len(topic_model.get_topics()) - 1
        self.logger.info("")
        self.logger.info("=" * 70)
        self.logger.info(f"✅ COMPLETE: {initial_topics} → {final_topics} topics")
        self.logger.info("=" * 70)
        
        return topic_model
    
    def evaluate_topics(self, topic_model: BERTopic, documents: List[str]) -> Dict:
        """
        Evaluate topic quality using same metrics as eval_after_outlier_reduction.py
        
        Metrics:
        - Topic Diversity (TD): % unique words across topics (target: >0.7)
        - Pairwise Diversity: Avg Jaccard distance between topic pairs (target: >0.8)
        - C_V Coherence: Word co-occurrence coherence (target: >0.55)
        """
        self.logger.info("")
        self.logger.info("📊 Evaluating topic quality...")
        
        # Get topic keywords
        topics = topic_model.get_topics()
        topic_keywords = []
        for topic_id, words in topics.items():
            if topic_id != -1:
                keywords = [word for word, _ in words[:10]]
                topic_keywords.append(keywords)
        
        n_topics = len(topic_keywords)
        self.logger.info(f"  Topics to evaluate: {n_topics}")
        
        # 1. Topic Diversity (TD)
        all_words = []
        for keywords in topic_keywords:
            all_words.extend(keywords)
        unique_words = set(all_words)
        td = len(unique_words) / len(all_words) if all_words else 0
        self.logger.info(f"  Topic Diversity: {td:.4f} ({'✓' if td > 0.7 else '⚠'})")
        
        # 2. Pairwise Diversity (sample if many topics)
        import random
        topics_sets = [set(kw) for kw in topic_keywords]
        
        if n_topics < 2:
            pwd = 1.0
        elif n_topics > 200:
            # Sample pairs for efficiency
            random.seed(42)
            n_samples = min(5000, n_topics * (n_topics - 1) // 2)
            diversities = []
            for _ in range(n_samples):
                i, j = random.sample(range(n_topics), 2)
                intersection = len(topics_sets[i] & topics_sets[j])
                union = len(topics_sets[i] | topics_sets[j])
                jaccard = intersection / union if union > 0 else 0
                diversities.append(1 - jaccard)
            pwd = np.mean(diversities)
        else:
            diversities = []
            for i in range(n_topics):
                for j in range(i + 1, n_topics):
                    intersection = len(topics_sets[i] & topics_sets[j])
                    union = len(topics_sets[i] | topics_sets[j])
                    jaccard = intersection / union if union > 0 else 0
                    diversities.append(1 - jaccard)
            pwd = np.mean(diversities)
        
        self.logger.info(f"  Pairwise Diversity: {pwd:.4f} ({'✓' if pwd > 0.8 else '⚠'})")
        
        # 3. C_V Coherence (optional, requires gensim)
        cv = None
        try:
            from gensim.models.coherencemodel import CoherenceModel
            from gensim.corpora import Dictionary
            
            # Sample documents for speed
            sample_size = min(50000, len(documents))
            sampled_docs = random.sample(documents, sample_size) if len(documents) > sample_size else documents
            texts = [doc.lower().split() for doc in sampled_docs if isinstance(doc, str)]
            
            dictionary = Dictionary(texts)
            dictionary.filter_extremes(no_below=5, no_above=0.5)
            valid_words = set(dictionary.token2id.keys())
            
            # Filter topics to valid words
            filtered_topics = []
            for topic in topic_keywords:
                valid_topic_words = [w for w in topic if w in valid_words]
                if len(valid_topic_words) >= 2:
                    filtered_topics.append(valid_topic_words)
            
            if filtered_topics:
                coherence_model = CoherenceModel(
                    topics=filtered_topics,
                    texts=texts,
                    dictionary=dictionary,
                    coherence='c_v',
                    processes=4
                )
                cv = coherence_model.get_coherence()
                quality = "Excellent" if cv > 0.65 else "Good" if cv > 0.55 else "Fair" if cv > 0.45 else "Low"
                self.logger.info(f"  C_V Coherence: {cv:.4f} ({quality})")
            else:
                self.logger.warning("  C_V Coherence: skipped (no valid topics)")
                
        except ImportError:
            self.logger.warning("  C_V Coherence: skipped (gensim not installed)")
        except Exception as e:
            self.logger.warning(f"  C_V Coherence: failed ({e})")
        
        return {
            "n_topics": n_topics,
            "topic_diversity": td,
            "pairwise_diversity": pwd,
            "cv_coherence": cv,
            "max_topic_share": self.max_topic_share,
        }
    
    def save_final_results(self, topic_model: BERTopic, documents: List[str], labels: Dict[int, str]):
        """Save final model and results"""
        self.logger.info("")
        self.logger.info("💾 Saving final results...")
        
        # Save model
        model_path = self.output_dir / "model" / "bertopic_model"
        topic_model.save(str(model_path), serialization="safetensors", save_ctfidf=True)
        
        # Save topic info with labels
        topic_info = topic_model.get_topic_info()
        topic_info['LLM_Label'] = topic_info['Topic'].map(labels)
        topic_info.to_csv(self.output_dir / "results" / "topic_info_final.csv", index=False)
        
        # Save document topics (with text for evaluation)
        doc_topics = pd.DataFrame({
            "Document": range(len(documents)),
            "Topic": topic_model.topics_,
            "text": documents,  # Include text for downstream evaluation
        })
        doc_topics.to_csv(self.output_dir / "results" / "document_topics.csv", index=False)
        
        # Save labels
        labels_df = pd.DataFrame([
            {"Topic": tid, "LLM_Label": label} 
            for tid, label in sorted(labels.items())
        ])
        labels_df.to_csv(self.output_dir / "results" / "topic_labels_llm.csv", index=False)
        
        # Evaluate topics
        eval_results = self.evaluate_topics(topic_model, documents)
        
        # Save metadata with evaluation
        metadata = {
            "stage1_target": self.stage1_target,
            "stage2_target": self.stage2_target,
            "final_topics": len(topic_model.get_topics()) - 1,
            "llm_model": self.model_name,
            "total_llm_merges": len(self.merge_history),
            "max_topic_share": self.max_topic_share,
            "evaluation": eval_results,
            "timestamp": datetime.now().isoformat(),
        }
        
        with open(self.output_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save evaluation separately
        with open(self.output_dir / "results" / "evaluation.json", 'w') as f:
            json.dump(eval_results, f, indent=2)
        
        self.logger.info(f"✓ Final model saved to {model_path}")
        self.logger.info(f"✓ Results saved to {self.output_dir / 'results'}")
        self.logger.info(f"✓ Evaluation saved to {self.output_dir / 'results' / 'evaluation.json'}")


def main():
    parser = argparse.ArgumentParser(description="Hybrid Topic Reduction: BERTopic + LLM")
    parser.add_argument("--input-model", required=True, help="Path to input BERTopic model")
    parser.add_argument("--documents", required=True, help="Path to documents CSV")
    parser.add_argument("--text-column", default="text", help="Column name for text")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--stage1-target", type=int, default=200, 
                       help="Target topics after BERTopic reduction (default: 200)")
    parser.add_argument("--stage2-target", type=int, default=60, 
                       help="Target topics after LLM refinement (default: 60)")
    parser.add_argument("--model-name", default="Qwen/Qwen3-30B-A3B", help="LLM model name")
    parser.add_argument("--topic-info", default=None, help="Path to enriched topic_info.csv")
    parser.add_argument("--num-gpus", type=int, default=1, help="Number of GPUs")
    parser.add_argument("--max-topic-share", type=float, default=0.20,
                       help="Max share of docs in one topic (default: 0.20 = 20%%)")
    
    args = parser.parse_args()
    
    # Load documents
    print(f"Loading documents from {args.documents}...")
    df = pd.read_csv(args.documents)
    documents = df[args.text_column].tolist()
    print(f"✓ Loaded {len(documents):,} documents")
    
    # Initialize and run
    reduction = HybridTopicReduction(
        input_model_path=args.input_model,
        output_dir=args.output_dir,
        stage1_target=args.stage1_target,
        stage2_target=args.stage2_target,
        model_name=args.model_name,
        topic_info_path=args.topic_info,
        max_topic_share=args.max_topic_share,
    )
    
    reduction.run(documents, num_gpus=args.num_gpus)
    
    print("\n🎉 Hybrid topic reduction completed successfully!")


if __name__ == "__main__":
    main()
