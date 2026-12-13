"""
LLM Labeling Module
==============================

Description:
Use an LLM to assign zero-shot labels to users and write them back to Neo4j.
Supports OpenAI API, HuggingFace API (via Groq), and local HuggingFace models.
Can read from Neo4j(didnot check since database crashed) or CSV/Parquet files as fallback.

Core functions:
- LLMLabeler: Main class for labeling users with LLMs
- run_labeling_pipeline: Entry point for executing the labeling process

"""

from __future__ import annotations

import sys
import os
import json
import logging
import random
from typing import Any, Dict, Iterable, List, Optional
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from openai import OpenAI

from master.User_Node_Extension.config import LLMConfig, Neo4jConfig, PipelineConfig
from master.User_Node_Extension.src.neo4j_utils import batch_update_nodes, stream_cypher_query, get_driver

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LLMLabeler:
    """
    Use an LLM to assign zero-shot labels to users and write them back to Neo4j.
    Supports OpenAI API, HuggingFace API (via Groq), and local HuggingFace models.
    Can read from Neo4j or CSV/Parquet files as fallback.
    """

    def __init__(
        self,
        llm_config: LLMConfig,
        labels: List[str],
        data_source: str = "neo4j",
        data_path: Optional[Path] = None,
        user_list_path: Optional[Path] = None,
        neo4j_config: Optional[Neo4jConfig] = None,
        pipeline_config: Optional[PipelineConfig] = None,
    ):
        """
        Initialize the LLM labeler with a specific configuration.
        """
        self.llm_config = llm_config
        self.labels = labels
        self.label_property = llm_config.label_property
        self.prompt_template = llm_config.prompt_template
        self.data_source = data_source
        self.data_path = data_path
        self.user_list_path = user_list_path
        
        self.neo4j_config = neo4j_config or Neo4jConfig()
        self.pipeline_config = pipeline_config or PipelineConfig()
        
        # Initialize the appropriate client/model based on provider
        if llm_config.provider == "openai":
            if not llm_config.api_key:
                raise ValueError("OPENAI_API_KEY is not set in the environment.")
            self.client = OpenAI(api_key=llm_config.api_key)
            self.model = None
            self.tokenizer = None
            logger.info(f"Initialized OpenAI client with model: {llm_config.model_id}")
            
        elif llm_config.provider == "huggingface":
            if not llm_config.api_key:
                raise ValueError("HF_TOKEN is not set in the environment.")
            self.client = OpenAI(
                base_url="https://api-inference.huggingface.co/v1/",
                api_key=llm_config.api_key,
            )
            self.model = None
            self.tokenizer = None
            logger.info(f"Initialized HuggingFace client with model: {llm_config.model_id}")
        
        elif llm_config.provider == "groq":
            if not llm_config.api_key:
                raise ValueError("GROQ_API_KEY is not set in the environment.")
            self.client = OpenAI(
                base_url="https://api.groq.com/openai/v1",
                api_key=llm_config.api_key,
            )
            self.model = None
            self.tokenizer = None
            logger.info(f"Initialized Groq client with model: {llm_config.model_id}")
        
        elif llm_config.provider == "local":
            logger.info(f"Loading local model: {llm_config.model_id}")
            self.client = None
            
            # Check if accelerate is available
            try:
                import accelerate
                can_use_device_map = True
            except ImportError:
                can_use_device_map = False
                logger.warning("accelerate not installed. Using manual device placement.")
            
            device = llm_config.model_kwargs.get("device", "cuda" if torch.cuda.is_available() else "cpu")
            logger.info(f"Using device: {device}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                llm_config.model_id,
                token=llm_config.api_key,
            )
            
            # Prepare model kwargs
            model_kwargs = {
                "torch_dtype": torch.bfloat16,
                **llm_config.model_kwargs
            }
            
            # Only use device_map if accelerate is available
            if can_use_device_map and "device_map" in model_kwargs:
                pass  # Keep device_map
            elif "device_map" in model_kwargs:
                model_kwargs.pop("device_map")
                logger.warning("Removed device_map from kwargs (accelerate not available)")
            
            self.model = AutoModelForCausalLM.from_pretrained(
                llm_config.model_id,
                token=llm_config.api_key,
                **model_kwargs
            )
            
            # Manual device placement if not using device_map
            if not can_use_device_map or "device_map" not in llm_config.model_kwargs:
                self.model = self.model.to(device)
            
            logger.info(f"Model loaded successfully")
    
        else:
            raise ValueError(f"Unsupported provider: {llm_config.provider}")

    def fetch_stratified_users(self, limit: Optional[int] = None, sample_p: float = 0.1) -> List[Dict[str, Any]]:
        """Fetch stratified sample of users from Neo4j or CSV/Parquet."""
        if self.data_source == "neo4j":
            return self._fetch_from_neo4j(limit, sample_p)
        elif self.data_source in ["csv", "parquet"]:
            return self._fetch_from_file(limit, sample_p)
        else:
            raise ValueError(f"Unsupported data source: {self.data_source}")
    
    #TODO: check after neo4j fix
    def _fetch_from_neo4j(self, limit: Optional[int] = None, sample_p: float = 0.1) -> List[Dict[str, Any]]:
        """Fetch users from Neo4j database."""
        query = self.pipeline_config.cypher_queries["fetch_users_stratified"]
        
        if not query or query.strip() == "":
            logger.warning("Neo4j query is empty (database unavailable). Falling back to file.")
            return self._fetch_from_file(limit)
        
        driver = get_driver()
        users = []
        
        try:
            with driver.session() as session:
                logger.info("Fetching stratified user sample from Neo4j...")
                result = session.run(query)
                
                for record in result:
                    users.append({
                        "username": record["username"],
                        "description": record["description"],
                        "verified": record["verified"],
                        "interaction": record["interaction"],
                        "stratum": record["stratum"],
                        "tweet_t_texts": record["tweet_texts"],
                        "reply_texts": record["reply_texts"],
                        "tweet_m_texts": record.get("tweet_m_texts"),
                    })
                
                logger.info(f"Fetched {len(users)} users from Neo4j")
                
                if limit:
                    users = self._stratified_sample(users, limit)
                    logger.info(f"Stratified sampling: selected {len(users)} users")
                else:
                    # Full mode: sample 10% stratified
                    sample_size = int(len(users) * sample_p)
                    users = self._stratified_sample(users, sample_size)
                    logger.info(f"Full mode: stratified sampling 10% = {len(users)} users")
                
                self._log_stratum_distribution(users)
                
        except Exception as e:
            logger.error(f"Error fetching users from Neo4j: {e}")
            logger.info("Attempting file fallback...")
            return self._fetch_from_file(limit)
        finally:
            driver.close()
        
        return users
    
    def _fetch_from_file(self, limit: Optional[int] = None, sample_p: float = 0.1) -> List[Dict[str, Any]]:
        """
        Fetch users from CSV or Parquet file with stratified sampling.
        
        Full mode (limit=None): Samples 10% of all users (~24k from 234k) stratified by stratum
        Test mode (limit=10): Samples exactly 10 users stratified by stratum
        """
        if not self.data_path or not self.data_path.exists():
            raise ValueError(f"Data path not found: {self.data_path}")
        
        logger.info(f"Loading user data from {self.data_path}")
        
        # Load file
        if self.data_path.suffix == ".csv":
            df = pd.read_csv(self.data_path)
        elif self.data_path.suffix == ".parquet":
            df = pd.read_parquet(self.data_path)
        else:
            raise ValueError(f"Unsupported file format: {self.data_path.suffix}")
        
        logger.info(f"Loaded {len(df)} rows from file")
        
        # Group by username_lower and aggregate
        users = []
        for username_lower, group in df.groupby('username_lower'):
            description = group['description'].iloc[0]
            verified = group.get('verified', pd.Series([False])).iloc[0]
            
            # for clear version with top 5 score
            # Sort by timestamp and take most recent 5 of each type
            tweet_texts = (
                group[group['type'] == 'tweet']
                .sort_values('score', ascending=False)['text']
                .head(5)
                .tolist()
            )
            tweet_mention_texts = (
                group[group['type'] == 'tweet_mention']
                .sort_values('score', ascending=False)['text']
                .head(5)
                .tolist()
            )
            reply_mention_texts = (
                group[group['type'] == 'reply_mention']
                .sort_values('score', ascending=False)['text']
                .head(5)
                .tolist()
            )
            
            interaction_count = len(group)
            stratum = self._classify_stratum(interaction_count)
            
            user_data = {
                "username": username_lower,  # Store username_lower as username
                "description": description if pd.notna(description) else "",
                "verified": verified if pd.notna(verified) else False,
                "tweet_t_texts": tweet_texts,
                "reply_texts": reply_mention_texts,
                "tweet_m_texts": tweet_mention_texts,
                "interaction": interaction_count,
                "stratum": stratum
            }
            users.append(user_data)
        
        logger.info(f"Processed {len(users)} unique users from file")
        
        # Filter by user list if provided
        if self.user_list_path:
            logger.info(f"Loading user list from: {self.user_list_path}")
            with open(self.user_list_path, 'r') as f:
                target_usernames = set(line.strip() for line in f if line.strip())
            
            original_count = len(users)
            users = [u for u in users if u['username'] in target_usernames]
            logger.info(f"Filtered by user list: {original_count} → {len(users)} users")
            
            # Verify we found all target users
            found_usernames = {u['username'] for u in users}
            missing = target_usernames - found_usernames
            if missing:
                logger.warning(f"{len(missing)} users from list not found in data file")
            
            self._log_stratum_distribution(users)
            return users
        
        # Apply stratified sampling if no user list provided
        if limit:
            # Test mode: sample exactly 'limit' users
            users = self._stratified_sample(users, limit)
            logger.info(f"Test mode: stratified sampling = {len(users)} users")
        else:
            # Full mode: sample 10% of all users stratified
            sample_size = int(len(users) * sample_p)
            users = self._stratified_sample(users, sample_size)
            logger.info(f"Full mode: stratified sampling {sample_p*100:.0f}% = {len(users)} users from {len(users) / 0.1:.0f} total")
        
        self._log_stratum_distribution(users)
        
        return users
    
    def _stratified_sample(self, users: List[Dict[str, Any]], sample_size: int) -> List[Dict[str, Any]]:
        """
        Sample users proportionally from each stratum.
        
        Args:
            users: List of user dictionaries with 'stratum' field
            sample_size: Total number of users to sample
            
        Returns:
            Stratified sample of users but in balanced manner
        """
        # Group users by stratum
        strata = {}
        for user in users:
            s = user['stratum']
            if s not in strata:
                strata[s] = []
            strata[s].append(user)
        
        # Calculate proportional sample sizes for each stratum
        total_users = len(users)
        sampled_users = []
        # strata defined by interation counts
        # very low: 0-5
        # low: 6-10
        # medium: 11-20
        # high: 21-40
        # very high: 41+
        strata_criteria = ['very low', 'low', 'medium', 'high', 'very high']

        
        logger.info(f"Stratified sampling from {total_users} users in balanced manner:")
        for stratum in strata_criteria:
            if stratum not in strata:
                continue
            
            stratum_users = strata[stratum]
            # each stratum has same sample size of users
            stratum_sample_size = int(sample_size / len(strata_criteria))
            stratum_proportion = stratum_sample_size / len(stratum_users)
            
            # Ensure we don't sample more than available
            stratum_sample_size = min(stratum_sample_size, len(stratum_users))
            
            # Random sample from this stratum
            if stratum_sample_size > 0:
                sampled = random.sample(stratum_users, stratum_sample_size)
                sampled_users.extend(sampled)
            
            logger.info(f"  {stratum:12s}: {len(stratum_users):5d} total → {stratum_sample_size:4d} sampled ({stratum_proportion*100:.1f}%)")
        
        # If we haven't reached sample_size due to rounding, randomly add more
        if len(sampled_users) < sample_size:
            remaining = sample_size - len(sampled_users)
            unsampled = [u for u in users if u not in sampled_users]
            if remaining <= len(unsampled):
                sampled_users.extend(random.sample(unsampled, remaining))
                logger.info(f"  Added {remaining} more users to reach target sample size")
        
        logger.info(f"Total sampled: {len(sampled_users)} users")
        
        return sampled_users
    
    def _classify_stratum(self, interaction_count: int) -> str:
        """Classify user into stratum based on interaction count."""
        if interaction_count <= 5:
            return "very low"
        elif interaction_count <= 10:
            return "low"
        elif interaction_count <= 20:
            return "medium"
        elif interaction_count <= 40:
            return "high"
        else:
            return "very high"
    
    def _log_stratum_distribution(self, users: List[Dict[str, Any]]) -> None:
        """Log distribution of users across strata."""
        stratum_counts = {}
        for user in users:
            stratum = user["stratum"]
            stratum_counts[stratum] = stratum_counts.get(stratum, 0) + 1
        
        logger.info("Stratum distribution:")
        for stratum in ["very low", "low", "medium", "high", "very high"]:
            count = stratum_counts.get(stratum, 0)
            pct = count / len(users) * 100 if users else 0
            logger.info(f"  {stratum:12s}: {count:5d} ({pct:5.1f}%)")

    def build_prompt(self, user: Dict[str, Any]) -> str:
        """Build classification prompt from user data."""
        labels_text = "\n".join([f"- {label.capitalize()}" for label in self.labels])
        
        # Use all available recent texts (already limited to 5 most recent)
        tweet_sample = " ".join(user.get("tweet_t_texts", []))
        reply_sample = " ".join(user.get("reply_texts", []))
        mention_sample = " ".join(user.get("tweet_m_texts", []))
        
        # Combine all behavior then truncate to 800 chars
        behavior = f"{tweet_sample} {reply_sample} {mention_sample}"[:800]
        
        prompt = self.prompt_template.format(
            labels=labels_text,
            username=user.get("username", "N/A"),
            is_verified=str(user.get("verified", False)),
            interaction=user.get("interaction", 0),
            description=user.get("description") or "No description available",
            tweet_t_text=tweet_sample if tweet_sample else "None",
            reply_text=reply_sample if reply_sample else "None",
            tweet_m_text=mention_sample if mention_sample else "None"
        )
        
        return prompt
    
    def call_llm(self, prompt: str) -> str:
        """Call the LLM with the given prompt."""
        if self.client:
            # API-based models
            response = self.client.chat.completions.create(
                model=self.llm_config.model_id,
                messages=[
                    {"role": "system", "content": "You are an expert social media analyst. Respond with only the label name (one word, lowercase)."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.llm_config.temperature,
                max_tokens=self.llm_config.max_tokens,
            )
            raw_response = response.choices[0].message.content.strip()
        else:
            # Local HuggingFace model
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.llm_config.max_tokens,
                    temperature=self.llm_config.temperature,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            
            raw_response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip()
        
        # Clean response: extract first word only
        raw_response = raw_response.split()[0].strip().lower() if raw_response else ""
        raw_response = raw_response.strip('.,!?"\'')
        
        return raw_response
    
    def normalize_label(self, raw_response: str) -> str:
        """Normalize LLM response to match predefined labels."""
        cleaned = raw_response.strip().lower()
        
        if cleaned in self.labels:
            return cleaned
        
        # Mapping common variations to standard labels, more is better
        label_mapping = {
            "scientist": "scientist/academic",
            "academic": "scientist/academic",
            "researcher": "scientist/academic",
            "ngo": "ngo",
            "non-governmental organization": "ngo",
            "nonprofit": "ngo",
            "org": "organization",
            "company": "organization",
            "business": "organization",
            "college": "organization",
            "university": "organization",
            "individual": "citizen",
            "user": "citizen",
            "general public": "citizen",
        }
        
        for key, value in label_mapping.items():
            if key in cleaned:
                return value
        
        for label in self.labels:
            if label in cleaned:
                return label
        
        logger.warning(f"Could not normalize label: '{raw_response}' → defaulting to 'other'")
        return "other"

    def run(
        self,
        sample_p: float = 0.1, # default sample size
        test_mode: bool = False,
        save_results: bool = True,
        chunk_start: Optional[int] = None,
        chunk_end: Optional[int] = None,
        output_path: Optional[Path] = None,
        checkpoint_every: int = 1000,
    ) -> Dict[str, Any]:
        """
        Main execution loop for labeling users.
        
        Args:
            sample_p: Sampling ratio for stratified sampling (0.0-1.0)
            test_mode: If True, only process first 10 users for testing
            save_results: If True, write results back to Neo4j (or save to CSV)
            chunk_start: Start index for chunking (inclusive)
            chunk_end: End index for chunking (exclusive)  
            output_path: Custom output path for results CSV
            checkpoint_every: Save checkpoint every N users
            
        Returns:
            Dictionary with statistics and results
        """
        logger.info("="*60)
        logger.info(f"Starting LLM labeling with model={self.llm_config.model_id}")
        logger.info(f"Provider: {self.llm_config.provider}")
        logger.info(f"Data source: {self.data_source}")
        logger.info(f"Labels: {self.labels}")
        logger.info(f"Will write to property: {self.label_property}")
        
        if chunk_start is not None and chunk_end is not None:
            logger.info(f"Chunking: Users {chunk_start} to {chunk_end}")
        elif test_mode:
            logger.info(f"Test mode: Processing 10 users")
        else:
            logger.info(f"Full mode: Processing {sample_p*100:.0f}% of all users with stratified sampling")
        
        logger.info("="*60)
        
        # Fetch users with stratified sampling
        limit = 10 if test_mode else None
        users = self.fetch_stratified_users(limit=limit, sample_p=sample_p)
        
        # Apply chunking if specified
        if chunk_start is not None and chunk_end is not None and not test_mode:
            original_count = len(users)
            users = users[chunk_start:chunk_end]
            logger.info(f"Chunked: {original_count} → {len(users)} users (indices {chunk_start}:{chunk_end})")
        
        total_users = len(users)
        logger.info(f"Processing {total_users} users...")
        
        # Track statistics
        stats = {
            "total_processed": 0,
            "errors": 0,
            "label_counts": {label: 0 for label in self.labels},
            "stratum_distribution": {},
            "results": [],
        }
        
        rows_to_write = []
        
        try:
            for i, user in enumerate(users, 1):
                try:
                    prompt = self.build_prompt(user)
                    raw_response = self.call_llm(prompt)
                    label = self.normalize_label(raw_response)
                    
                    stats["total_processed"] += 1
                    stats["label_counts"][label] = stats["label_counts"].get(label, 0) + 1
                    
                    stratum = user["stratum"]
                    if stratum not in stats["stratum_distribution"]:
                        stats["stratum_distribution"][stratum] = {}
                    stats["stratum_distribution"][stratum][label] = \
                        stats["stratum_distribution"][stratum].get(label, 0) + 1
                    
                    # Store result with simplified format: username, label
                    result = {
                        "username": user["username"],
                        "label": label,
                    }
                    rows_to_write.append(result)
                    stats["results"].append(result)
                    
                    if i % 10 == 0 or i == total_users:
                        logger.info(
                            f"Progress: {i}/{total_users} ({i/total_users*100:.1f}%) - "
                            f"Latest: {user['username']} -> {label}"
                        )
                    
                    # Checkpoint every N users
                    if i % checkpoint_every == 0 and save_results and output_path:
                        checkpoint_path = output_path.parent / f"checkpoint_{output_path.stem}_{i}.csv"
                        df_checkpoint = pd.DataFrame(rows_to_write)
                        df_checkpoint.to_csv(checkpoint_path, index=False)
                        logger.info(f"✓ Checkpoint saved: {checkpoint_path}")
                        
                except Exception as e:
                    logger.error(f"Error processing user {user.get('username')}: {e}")
                    stats["errors"] += 1
                    continue
            
            # Write final results
            if save_results and rows_to_write:
                if self.data_source == "neo4j":
                    logger.info(f"Writing {len(rows_to_write)} labels to Neo4j...")
                    update_query = (
                        "UNWIND $rows AS row "
                        "MATCH (u:User {username: row.username}) "
                        f"SET u.{self.label_property} = row.label"
                    )
                    batch_update_nodes(rows_to_write, cypher_template=update_query)
                    logger.info(f"✓ Successfully wrote {len(rows_to_write)} labels to Neo4j")
                else:
                    if output_path is None:
                        output_path = Path(f"labeled_users_{self.label_property}.csv")
                    
                    df = pd.DataFrame(rows_to_write)
                    df.to_csv(output_path, index=False)
                    logger.info(f"✓ Saved results to {output_path}")
                    
        except Exception as e:
            logger.error(f"Fatal error in labeling pipeline: {e}")
            raise
        
        # Log final statistics
        logger.info("="*60)
        logger.info("LLM LABELING COMPLETED")
        logger.info("="*60)
        logger.info(f"Total processed: {stats['total_processed']}")
        logger.info(f"Errors: {stats['errors']}")
        logger.info(f"\nLabel distribution:")
        for label, count in sorted(stats["label_counts"].items(), key=lambda x: -x[1]):
            pct = count / stats["total_processed"] * 100 if stats["total_processed"] > 0 else 0
            logger.info(f"  {label}: {count} ({pct:.1f}%)")
        
        if not test_mode:
            logger.info(f"\nLabel distribution by stratum:")
            for stratum in ["very low", "low", "medium", "high", "very high"]:
                if stratum in stats["stratum_distribution"]:
                    logger.info(f"\n  {stratum.upper()}:")
                    for label, count in stats["stratum_distribution"][stratum].items():
                        logger.info(f"    {label}: {count}")
        
        logger.info("="*60)
        
        return stats


def run_labeling_pipeline(
    config: LLMConfig, 
    sample_p: float = 0.1,
    test_mode: bool = False, 
    data_source: str = "neo4j", 
    data_path: Optional[Path] = None,
    user_list_path: Optional[Path] = None,
    chunk_start: Optional[int] = None,
    chunk_end: Optional[int] = None, 
    output_path: Optional[Path] = None,
    neo4j_config: Optional[Neo4jConfig] = None,
    pipeline_config: Optional[PipelineConfig] = None,
) -> Dict[str, Any]:
    """Main entry point for LLM labeling with stratified sampling and chunking."""
    # defualt labels
    predefined_labels = [
        "journalist",
        "politician",
        "activist",
        "ngo",
        "scientist/academic",
        "citizen",
        "organization",
        "other"
    ]
    
    labeler = LLMLabeler(
        llm_config=config,
        labels=predefined_labels,
        data_source=data_source,
        data_path=data_path,
        user_list_path=user_list_path,
        neo4j_config=neo4j_config,
        pipeline_config=pipeline_config,
    )
    stats = labeler.run(
        sample_p=sample_p,
        test_mode=test_mode,
        chunk_start=chunk_start,
        chunk_end=chunk_end,
        output_path=output_path
    )
    
    return stats


if __name__ == "__main__":
    from master.User_Node_Extension.config import QWEN_CONFIG, MIXTRAL_CONFIG
    
    data_path = Path("data/user_documents/active_user_document_clean.parquet")
    
    run_labeling_pipeline(
        config=QWEN_CONFIG,
        test_mode=True,
        data_source="parquet",
        data_path=data_path
    )