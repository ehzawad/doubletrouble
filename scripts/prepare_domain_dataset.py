# -*- coding: utf-8 -*-
"""
Domain Classifier Dataset Preparation

Creates training data for the binary domain classifier by:
1. Loading in-domain questions from question_tag.csv (78K NID questions)
2. Collecting out-of-domain questions from Bengali QA datasets
3. Mining hard negatives using semantic similarity
4. Generating template-based hard negatives

Output: full_dataset/training_data/domain_classifier_train.csv
"""

import argparse
import json
import logging
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import List, Dict, Tuple, Set

import numpy as np
import pandas as pd
from tqdm import tqdm

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from bnunicodenormalizer import Normalizer
from e5.dataset_validation import validate_question_tag_csv

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Text preprocessing (matches e5_main.py)
bnorm = Normalizer(allow_english=True)
cleaning_pattern = re.compile(r"[-=+,#/\:^.@*\"※~ㆍ!』'|\(\)\[\]`'…》\"\"\'·।?]")


def normalized_text(sentence: str) -> str:
    """Normalize Bengali text"""
    normalized_txt = []
    words = sentence.split(" ")
    for word in words:
        result = bnorm(word)
        normalized_word = result["normalized"] if result["normalized"] is not None else word
        normalized_txt.append(normalized_word)
    return " ".join(normalized_txt)


def clean_text(sentence: str) -> str:
    """Remove punctuation and lowercase"""
    sentence = cleaning_pattern.sub("", sentence)
    return " ".join(sentence.split()).lower()


def preprocess_question(question: str) -> str:
    """Full preprocessing pipeline matching e5_main.py"""
    return normalized_text(clean_text(str(question)))


# ═══════════════════════════════════════════════════════════════════════════════
# Template-based Hard Negative Generation
# ═══════════════════════════════════════════════════════════════════════════════

# Templates: (NID-specific term, [out-of-domain replacements])
HARD_NEGATIVE_TEMPLATES = [
    # Document types
    ("NID", ["পাসপোর্ট", "ড্রাইভিং লাইসেন্স", "ব্যাংক কার্ড", "জন্ম সনদ", "বিবাহ সনদ"]),
    ("জাতীয় পরিচয়পত্র", ["পাসপোর্ট", "ড্রাইভিং লাইসেন্স", "জন্ম সনদ"]),
    ("স্মার্ট কার্ড", ["ক্রেডিট কার্ড", "ডেবিট কার্ড", "ATM কার্ড", "সিম কার্ড"]),
    ("ভোটার আইডি", ["স্টুডেন্ট আইডি", "অফিস আইডি", "হাসপাতাল আইডি"]),
    ("ভোটার কার্ড", ["ক্রেডিট কার্ড", "রেশন কার্ড", "লাইব্রেরি কার্ড"]),

    # Organizations
    ("নির্বাচন কমিশন", ["শিক্ষা বোর্ড", "স্বাস্থ্য মন্ত্রণালয়", "পুলিশ", "ব্যাংক"]),
    ("ইসি", ["পুলিশ", "ব্যাংক", "বিশ্ববিদ্যালয়", "হাসপাতাল"]),

    # Actions specific to NID
    ("ভোটার নিবন্ধন", ["স্কুল ভর্তি", "হাসপাতাল ভর্তি", "ব্যাংক একাউন্ট"]),
    ("আইডি সংশোধন", ["রিপোর্ট সংশোধন", "গ্রেড সংশোধন", "বিল সংশোধন"]),

    # Biometric
    ("আঙুলের ছাপ", ["সাক্ষর", "ছবি", "ডকুমেন্ট"]),
    ("বায়োমেট্রিক", ["অনলাইন", "অফলাইন", "ম্যানুয়াল"]),
]

# General Bengali questions (easy negatives)
EASY_NEGATIVE_QUESTIONS = [
    "বাংলাদেশের রাজধানী কোথায়",
    "ঢাকা থেকে চট্টগ্রাম কত কিলোমিটার",
    "আজকের আবহাওয়া কেমন",
    "বাংলাদেশের জাতীয় ফুল কি",
    "পদ্মা সেতু কত কিলোমিটার লম্বা",
    "বাংলাদেশের মুক্তিযুদ্ধ কবে হয়েছিল",
    "একুশে ফেব্রুয়ারি কি দিবস",
    "বিজয় দিবস কবে পালিত হয়",
    "বাংলাদেশের প্রথম রাষ্ট্রপতি কে ছিলেন",
    "সুন্দরবন কোথায় অবস্থিত",
    "কক্সবাজার সমুদ্র সৈকত কত লম্বা",
    "বাংলাদেশের জাতীয় পাখি কি",
    "পহেলা বৈশাখ কবে পালিত হয়",
    "বাংলাদেশের মুদ্রা কি",
    "ঢাকা বিশ্ববিদ্যালয় কবে প্রতিষ্ঠিত হয়",
    "বাংলাদেশে কয়টি বিভাগ আছে",
    "চট্টগ্রাম বন্দর কোথায়",
    "বাংলাদেশের সর্বোচ্চ পর্বত কোনটি",
    "জাতীয় সংসদ ভবন কে ডিজাইন করেছেন",
    "বাংলাদেশের প্রধান রপ্তানি পণ্য কি",
    "গ্রামীণ ফোন কি ধরনের কোম্পানি",
    "বাংলাদেশে কয়টি জেলা আছে",
    "কুয়াকাটা সমুদ্র সৈকত কোন জেলায়",
    "রবীন্দ্রনাথ ঠাকুর কবে জন্মগ্রহণ করেন",
    "নজরুল ইসলাম কি লিখেছেন",
    "বাংলাদেশের জাতীয় খেলা কি",
    "ক্রিকেট বিশ্বকাপ কবে হবে",
    "বাংলাদেশ দল কত পয়েন্টে আছে",
    "আইপিএল কবে শুরু হবে",
    "মেসি কোন দলে খেলেন",
    "ফুটবল বিশ্বকাপ কে জিতেছে",
    "অলিম্পিক কোথায় হবে",
    "নোবেল পুরস্কার কে পেয়েছেন",
    "কম্পিউটার কে আবিষ্কার করেন",
    "ইন্টারনেট কিভাবে কাজ করে",
    "মোবাইল ফোন কি ক্ষতিকর",
    "সামাজিক যোগাযোগ মাধ্যম কি",
    "ফেসবুক কে তৈরি করেছে",
    "গুগল কিভাবে কাজ করে",
    "পাইথন প্রোগ্রামিং কি",
    "এআই কি",
    "রোবট কিভাবে কাজ করে",
    "ইলেকট্রিক গাড়ি কি ভালো",
    "সোলার প্যানেল কিভাবে কাজ করে",
    "গ্লোবাল ওয়ার্মিং কি",
    "জলবায়ু পরিবর্তন কেন হচ্ছে",
    "ভূমিকম্প কেন হয়",
    "সুনামি কিভাবে হয়",
    "ঘূর্ণিঝড় কি",
    "বন্যা কেন হয়",
]

# Other government service questions (medium-hard negatives)
OTHER_GOV_SERVICE_QUESTIONS = [
    # Passport
    "পাসপোর্ট করতে কি কি লাগে",
    "পাসপোর্ট রিনিউ করতে কত টাকা লাগে",
    "পাসপোর্ট হারিয়ে গেলে কি করব",
    "ই-পাসপোর্ট কিভাবে পাব",
    "পাসপোর্টে নাম সংশোধন কিভাবে করব",
    "পাসপোর্ট অফিসে কিভাবে যাব",
    "পাসপোর্ট কত দিনে পাওয়া যায়",
    "মেয়াদ উত্তীর্ণ পাসপোর্ট নবায়ন",

    # Driving License
    "ড্রাইভিং লাইসেন্স করতে কি লাগে",
    "ড্রাইভিং লাইসেন্স রিনিউ করতে কত টাকা",
    "ড্রাইভিং টেস্ট কিভাবে দিব",
    "লার্নার লাইসেন্স কিভাবে পাব",
    "ড্রাইভিং লাইসেন্স হারিয়ে গেলে কি করব",
    "ডিজিটাল ড্রাইভিং লাইসেন্স কি",

    # Birth Certificate
    "জন্ম সনদ অনলাইনে কিভাবে করব",
    "জন্ম সনদ সংশোধন করতে কি লাগে",
    "জন্ম সনদ হারিয়ে গেলে কি করব",
    "অনলাইন জন্ম নিবন্ধন কিভাবে করব",
    "জন্ম সনদে নাম ভুল সংশোধন",

    # Bank
    "ব্যাংক একাউন্ট খুলতে কি লাগে",
    "এটিএম কার্ড হারিয়ে গেলে কি করব",
    "মোবাইল ব্যাংকিং কিভাবে করব",
    "বিকাশ একাউন্ট খুলতে কি লাগে",
    "নগদ একাউন্ট কিভাবে খুলব",
    "ব্যাংক লোন কিভাবে পাব",

    # Education
    "এইচএসসি রেজাল্ট কবে দিবে",
    "বিশ্ববিদ্যালয়ে ভর্তি হতে কি লাগে",
    "অনার্স ভর্তি পরীক্ষা কবে",
    "প্রাইমারি স্কুলে ভর্তি কিভাবে করব",
    "মাদ্রাসা বোর্ডের রেজাল্ট কোথায় পাব",

    # Land
    "জমির দলিল কিভাবে করব",
    "খতিয়ান কি",
    "পর্চা কিভাবে পাব",
    "জমির মালিকানা কিভাবে যাচাই করব",
    "ই-পর্চা কি",

    # Tax
    "টিআইএন সার্টিফিকেট কিভাবে পাব",
    "আয়কর রিটার্ন কিভাবে দাখিল করব",
    "ভ্যাট রেজিস্ট্রেশন কিভাবে করব",

    # Other
    "বিদ্যুৎ বিল কিভাবে দিব",
    "গ্যাস বিল অনলাইনে কিভাবে দিব",
    "পানির বিল কোথায় দিব",
    "ট্রেনের টিকেট অনলাইনে কিভাবে কাটব",
    "বিমানের টিকেট বুকিং কিভাবে করব",
]


def generate_template_negatives(nid_questions: List[str], max_negatives: int = 10000) -> List[str]:
    """
    Generate hard negatives by replacing NID-specific terms with similar terms.

    Args:
        nid_questions: List of NID questions
        max_negatives: Maximum negatives to generate

    Returns:
        List of generated hard negative questions
    """
    logger.info("Generating template-based hard negatives...")

    negatives = []
    used_negatives = set()

    for question in tqdm(nid_questions, desc="Template negatives"):
        for source_term, replacements in HARD_NEGATIVE_TEMPLATES:
            if source_term.lower() in question.lower():
                for replacement in replacements:
                    # Case-insensitive replacement
                    negative = re.sub(
                        re.escape(source_term),
                        replacement,
                        question,
                        flags=re.IGNORECASE
                    )

                    # Only add if different from original and not duplicate
                    if negative != question and negative not in used_negatives:
                        negatives.append(negative)
                        used_negatives.add(negative)

                        if len(negatives) >= max_negatives:
                            logger.info(f"  Generated {len(negatives)} template negatives")
                            return negatives

    logger.info(f"  Generated {len(negatives)} template negatives")
    return negatives


def load_easy_negatives() -> List[str]:
    """Load pre-defined easy negative questions."""
    all_easy = EASY_NEGATIVE_QUESTIONS + OTHER_GOV_SERVICE_QUESTIONS
    return [preprocess_question(q) for q in all_easy]


# ═══════════════════════════════════════════════════════════════════════════════
# HuggingFace Dataset Loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_bengali_datasets(max_per_dataset: int = 10000) -> List[str]:
    """
    Load out-of-domain Bengali questions from HuggingFace datasets.

    Datasets:
    - csebuetnlp/banglaqa - Bengali Wikipedia QA
    - tydiqa (Bengali subset) - General QA

    Args:
        max_per_dataset: Maximum questions per dataset

    Returns:
        List of preprocessed questions
    """
    questions = []

    try:
        from datasets import load_dataset
    except ImportError:
        logger.warning("datasets library not installed. Run: pip install datasets")
        return questions

    # 1. BanglaQuAD - Bengali Wikipedia QA
    try:
        logger.info("Loading BanglaQuAD dataset...")
        banglaqa = load_dataset("csebuetnlp/banglaqa", split="train")

        count = 0
        for item in banglaqa:
            if 'question' in item and item['question']:
                q = preprocess_question(item['question'])
                if len(q) > 5:  # Filter too short
                    questions.append(q)
                    count += 1
                    if count >= max_per_dataset:
                        break

        logger.info(f"  Loaded {count} questions from BanglaQuAD")

    except Exception as e:
        logger.warning(f"Could not load BanglaQuAD: {e}")

    # 2. TyDiQA Bengali subset
    try:
        logger.info("Loading TyDiQA Bengali subset...")
        tydiqa = load_dataset("tydiqa", "secondary_task", split="train")

        count = 0
        for item in tydiqa:
            if item.get('language') == 'bengali' and 'question' in item:
                q = preprocess_question(item['question'])
                if len(q) > 5:
                    questions.append(q)
                    count += 1
                    if count >= max_per_dataset:
                        break

        logger.info(f"  Loaded {count} questions from TyDiQA Bengali")

    except Exception as e:
        logger.warning(f"Could not load TyDiQA: {e}")

    # 3. Try Bangla-Instruct if available
    try:
        logger.info("Loading Bangla-Instruct dataset...")
        bangla_instruct = load_dataset("md-nishat-008/Bangla-Instruct", split="train")

        count = 0
        for item in bangla_instruct:
            # Extract instruction/input as question-like text
            text = item.get('instruction', '') or item.get('input', '')
            if text and '?' in text:  # Only question-like content
                q = preprocess_question(text)
                if len(q) > 5:
                    questions.append(q)
                    count += 1
                    if count >= max_per_dataset:
                        break

        logger.info(f"  Loaded {count} questions from Bangla-Instruct")

    except Exception as e:
        logger.warning(f"Could not load Bangla-Instruct: {e}")

    return questions


# ═══════════════════════════════════════════════════════════════════════════════
# Semantic Hard Negative Mining
# ═══════════════════════════════════════════════════════════════════════════════

def mine_semantic_hard_negatives(
    nid_questions: List[str],
    ood_corpus: List[str],
    num_negatives: int = 5,
    range_min: int = 10,
    range_max: int = 100,
    max_score: float = 0.85,
    batch_size: int = 256
) -> List[str]:
    """
    Use sentence-transformers to find OOD questions that are semantically
    close to NID questions (hard negatives).

    Args:
        nid_questions: In-domain NID questions (anchors)
        ood_corpus: Out-of-domain corpus to search
        num_negatives: Number of negatives per anchor
        range_min: Skip top-N closest (might be false negatives)
        range_max: Consider top range_min to range_max
        max_score: Only include if similarity < this threshold
        batch_size: Batch size for encoding

    Returns:
        List of hard negative questions
    """
    if not ood_corpus:
        logger.warning("Empty OOD corpus, skipping semantic mining")
        return []

    try:
        from sentence_transformers import SentenceTransformer
        from sentence_transformers.util import mine_hard_negatives
    except ImportError:
        logger.warning("sentence-transformers not installed")
        return []

    logger.info("Mining semantic hard negatives...")
    logger.info(f"  NID anchors: {len(nid_questions)}")
    logger.info(f"  OOD corpus: {len(ood_corpus)}")

    # Sample NID questions if too many (for speed)
    sample_size = min(5000, len(nid_questions))
    nid_sample = random.sample(nid_questions, sample_size)

    # Load E5 model
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"  Loading E5 model on {device}...")
    model = SentenceTransformer("intfloat/multilingual-e5-large-instruct", device=device)

    # Encode NID questions (anchors)
    logger.info("  Encoding NID questions...")
    nid_embeddings = model.encode(
        nid_sample,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=batch_size
    )

    # Encode OOD corpus
    logger.info("  Encoding OOD corpus...")
    ood_embeddings = model.encode(
        ood_corpus,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=batch_size
    )

    # Compute similarity matrix using FAISS
    logger.info("  Computing similarities with FAISS...")
    try:
        import faiss

        # Build FAISS index for OOD corpus
        dim = ood_embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)  # Inner product = cosine for normalized vectors
        index.add(ood_embeddings.astype('float32'))

        # Search for each NID question
        hard_negatives = []
        hard_negatives_set = set()

        for i, nid_emb in enumerate(tqdm(nid_embeddings, desc="Mining hard negatives")):
            # Search top-K
            scores, indices = index.search(
                nid_emb.reshape(1, -1).astype('float32'),
                range_max
            )

            # Get candidates in range [range_min, range_max) with score < max_score
            for j in range(range_min, min(range_max, len(indices[0]))):
                idx = indices[0][j]
                score = scores[0][j]

                if score < max_score:
                    candidate = ood_corpus[idx]
                    if candidate not in hard_negatives_set:
                        hard_negatives.append(candidate)
                        hard_negatives_set.add(candidate)

                        if len(hard_negatives) >= num_negatives * sample_size:
                            break

            if len(hard_negatives) >= num_negatives * sample_size:
                break

        logger.info(f"  Mined {len(hard_negatives)} semantic hard negatives")
        return hard_negatives

    except ImportError:
        logger.warning("FAISS not installed, using numpy fallback (slower)")
        # Numpy fallback (slower)
        hard_negatives = []
        similarities = np.dot(nid_embeddings, ood_embeddings.T)

        for i in range(len(nid_sample)):
            scores = similarities[i]
            sorted_indices = np.argsort(-scores)  # Descending

            for j in range(range_min, min(range_max, len(sorted_indices))):
                idx = sorted_indices[j]
                score = scores[idx]

                if score < max_score:
                    hard_negatives.append(ood_corpus[idx])

        # Deduplicate
        hard_negatives = list(set(hard_negatives))
        logger.info(f"  Mined {len(hard_negatives)} semantic hard negatives")
        return hard_negatives


# ═══════════════════════════════════════════════════════════════════════════════
# Main Dataset Preparation
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_domain_dataset(
    output_path: Path,
    target_ratio: float = 1.0,
    use_huggingface: bool = True,
    use_semantic_mining: bool = True,
    force: bool = False
) -> pd.DataFrame:
    """
    Prepare the domain classifier training dataset.

    Args:
        output_path: Where to save the CSV
        target_ratio: Ratio of OOD to in-domain (1.0 = balanced)
        use_huggingface: Whether to download HuggingFace datasets
        use_semantic_mining: Whether to mine semantic hard negatives
        force: Overwrite existing file

    Returns:
        DataFrame with columns: question, label (1=in-domain, 0=out-of-domain)
    """
    if output_path.exists() and not force:
        logger.info(f"Dataset already exists: {output_path}")
        logger.info("Use --force to regenerate")
        return pd.read_csv(output_path)

    project_root = Path(__file__).parent.parent

    # 1. Load in-domain questions (NID)
    logger.info("=" * 60)
    logger.info("PHASE 1: Loading In-Domain Questions")
    logger.info("=" * 60)

    nid_csv = project_root / "full_dataset" / "question_tag.csv"
    _, df_nid = validate_question_tag_csv(nid_csv, return_df=True)

    nid_questions = df_nid['question'].apply(preprocess_question).tolist()
    nid_questions_set = set(nid_questions)

    logger.info(f"Loaded {len(nid_questions)} in-domain questions")

    # 2. Collect out-of-domain questions
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 2: Collecting Out-of-Domain Questions")
    logger.info("=" * 60)

    ood_questions = []

    # 2a. Easy negatives (pre-defined)
    easy_negs = load_easy_negatives()
    ood_questions.extend(easy_negs)
    logger.info(f"  Easy negatives: {len(easy_negs)}")

    # 2b. HuggingFace datasets
    if use_huggingface:
        hf_questions = load_bengali_datasets(max_per_dataset=15000)
        # Filter out any that overlap with NID
        hf_questions = [q for q in hf_questions if q not in nid_questions_set]
        ood_questions.extend(hf_questions)
        logger.info(f"  HuggingFace datasets: {len(hf_questions)}")

    # 2c. Template-based hard negatives
    template_negs = generate_template_negatives(nid_questions, max_negatives=15000)
    # Filter out any that overlap with NID
    template_negs = [q for q in template_negs if q not in nid_questions_set]
    ood_questions.extend(template_negs)
    logger.info(f"  Template negatives: {len(template_negs)}")

    # 2d. Semantic hard negatives
    if use_semantic_mining and len(ood_questions) > 1000:
        semantic_negs = mine_semantic_hard_negatives(
            nid_questions=nid_questions,
            ood_corpus=ood_questions,
            num_negatives=3,
            range_min=5,
            range_max=50,
            max_score=0.85
        )
        # These are already from ood_questions, so they're safe
        logger.info(f"  Semantic hard negatives: {len(semantic_negs)}")

    # Deduplicate OOD
    ood_questions = list(set(ood_questions))
    ood_questions = [q for q in ood_questions if q not in nid_questions_set]

    logger.info(f"\nTotal OOD questions (deduplicated): {len(ood_questions)}")

    # 3. Balance dataset
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 3: Creating Balanced Dataset")
    logger.info("=" * 60)

    target_ood = int(len(nid_questions) * target_ratio)

    if len(ood_questions) > target_ood:
        # Sample OOD to match ratio
        ood_questions = random.sample(ood_questions, target_ood)
        logger.info(f"Sampled OOD to {len(ood_questions)} (ratio={target_ratio})")
    else:
        logger.info(f"Using all {len(ood_questions)} OOD questions (ratio={len(ood_questions)/len(nid_questions):.2f})")

    # 4. Create final DataFrame
    data = []

    # In-domain (label=1)
    for q in nid_questions:
        data.append({'question': q, 'label': 1})

    # Out-of-domain (label=0)
    for q in ood_questions:
        data.append({'question': q, 'label': 0})

    df = pd.DataFrame(data)

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # 5. Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8')

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("DATASET CREATED SUCCESSFULLY")
    logger.info("=" * 60)
    logger.info(f"Output: {output_path}")
    logger.info(f"Total samples: {len(df)}")
    logger.info(f"  In-domain (1): {(df['label'] == 1).sum()}")
    logger.info(f"  Out-of-domain (0): {(df['label'] == 0).sum()}")
    logger.info(f"  Ratio: {(df['label'] == 0).sum() / (df['label'] == 1).sum():.2f}")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Prepare domain classifier training dataset"
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path(__file__).parent.parent / "full_dataset" / "training_data" / "domain_classifier_train.csv",
        help="Output CSV path"
    )
    parser.add_argument(
        '--ratio',
        type=float,
        default=0.5,
        help="Ratio of OOD to in-domain samples (default: 0.5)"
    )
    parser.add_argument(
        '--no-huggingface',
        action='store_true',
        help="Skip HuggingFace datasets (faster, fewer negatives)"
    )
    parser.add_argument(
        '--no-semantic-mining',
        action='store_true',
        help="Skip semantic hard negative mining (faster)"
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help="Overwrite existing dataset"
    )

    args = parser.parse_args()

    prepare_domain_dataset(
        output_path=args.output,
        target_ratio=args.ratio,
        use_huggingface=not args.no_huggingface,
        use_semantic_mining=not args.no_semantic_mining,
        force=args.force
    )


if __name__ == '__main__':
    main()
