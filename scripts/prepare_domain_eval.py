# -*- coding: utf-8 -*-
"""
Domain Classifier Evaluation Dataset Preparation

Creates held-out evaluation data with 3 categories:
1. In-domain: NID questions from sts_eval_updated.csv
2. Subtle OOD: Questions that LOOK like NID but aren't (passport, driving license, etc.)
3. Obvious OOD: Clearly unrelated questions (weather, sports, geography)

Output: full_dataset/evaluation/domain_eval.csv
"""

import argparse
import logging
import random
import re
import sys
from pathlib import Path
from typing import List, Set

import pandas as pd
from tqdm import tqdm

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from bnunicodenormalizer import Normalizer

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
# SUBTLE OOD: Template-based generation (looks like NID but isn't)
# ═══════════════════════════════════════════════════════════════════════════════

SUBTLE_OOD_TEMPLATES = [
    # Document types - replace NID terms with similar government docs
    ("NID", ["পাসপোর্ট", "ড্রাইভিং লাইসেন্স", "ব্যাংক কার্ড", "জন্ম সনদ", "বিবাহ সনদ"]),
    ("জাতীয় পরিচয়পত্র", ["পাসপোর্ট", "ড্রাইভিং লাইসেন্স", "জন্ম সনদ"]),
    ("স্মার্ট কার্ড", ["ক্রেডিট কার্ড", "ডেবিট কার্ড", "ATM কার্ড", "সিম কার্ড"]),
    ("ভোটার আইডি", ["স্টুডেন্ট আইডি", "অফিস আইডি", "হাসপাতাল আইডি"]),
    ("ভোটার কার্ড", ["ক্রেডিট কার্ড", "রেশন কার্ড", "লাইব্রেরি কার্ড"]),
    
    # Organizations - replace EC with other govt bodies
    ("নির্বাচন কমিশন", ["শিক্ষা বোর্ড", "স্বাস্থ্য মন্ত্রণালয়", "পুলিশ", "ব্যাংক"]),
    ("ইসি", ["পুলিশ", "ব্যাংক", "বিশ্ববিদ্যালয়", "হাসপাতাল"]),
    
    # Actions specific to NID
    ("ভোটার নিবন্ধন", ["স্কুল ভর্তি", "হাসপাতাল ভর্তি", "ব্যাংক একাউন্ট"]),
    ("আইডি সংশোধন", ["রিপোর্ট সংশোধন", "গ্রেড সংশোধন", "বিল সংশোধন"]),
    
    # Biometric
    ("আঙুলের ছাপ", ["সাক্ষর", "ছবি", "ডকুমেন্ট"]),
    ("বায়োমেট্রিক", ["অনলাইন", "অফলাইন", "ম্যানুয়াল"]),
]

# Additional subtle OOD - other government services that sound similar
SUBTLE_OOD_QUESTIONS = [
    # Passport
    "পাসপোর্ট করতে কি কি লাগে",
    "পাসপোর্ট রিনিউ করতে কত টাকা লাগে",
    "পাসপোর্ট হারিয়ে গেলে কি করব",
    "ই-পাসপোর্ট কিভাবে পাব",
    "পাসপোর্টে নাম সংশোধন কিভাবে করব",
    "পাসপোর্ট অফিসে কিভাবে যাব",
    "পাসপোর্ট কত দিনে পাওয়া যায়",
    "মেয়াদ উত্তীর্ণ পাসপোর্ট নবায়ন",
    "পাসপোর্টে ঠিকানা পরিবর্তন করতে কি লাগে",
    "পাসপোর্ট ফি কত টাকা",
    
    # Driving License
    "ড্রাইভিং লাইসেন্স করতে কি লাগে",
    "ড্রাইভিং লাইসেন্স রিনিউ করতে কত টাকা",
    "ড্রাইভিং টেস্ট কিভাবে দিব",
    "লার্নার লাইসেন্স কিভাবে পাব",
    "ড্রাইভিং লাইসেন্স হারিয়ে গেলে কি করব",
    "ডিজিটাল ড্রাইভিং লাইসেন্স কি",
    "ড্রাইভিং লাইসেন্সে নাম সংশোধন",
    "ড্রাইভিং লাইসেন্স অনলাইনে আবেদন",
    
    # Birth Certificate
    "জন্ম সনদ অনলাইনে কিভাবে করব",
    "জন্ম সনদ সংশোধন করতে কি লাগে",
    "জন্ম সনদ হারিয়ে গেলে কি করব",
    "অনলাইন জন্ম নিবন্ধন কিভাবে করব",
    "জন্ম সনদে নাম ভুল সংশোধন",
    "জন্ম সনদের কপি কোথায় পাব",
    
    # Bank
    "ব্যাংক একাউন্ট খুলতে কি লাগে",
    "এটিএম কার্ড হারিয়ে গেলে কি করব",
    "মোবাইল ব্যাংকিং কিভাবে করব",
    "বিকাশ একাউন্ট খুলতে কি লাগে",
    "নগদ একাউন্ট কিভাবে খুলব",
    "ব্যাংক লোন কিভাবে পাব",
    "ক্রেডিট কার্ড করতে কি লাগে",
    
    # Tax & TIN
    "টিআইএন সার্টিফিকেট কিভাবে পাব",
    "আয়কর রিটার্ন কিভাবে দাখিল করব",
    "ভ্যাট রেজিস্ট্রেশন কিভাবে করব",
    "টিআইএন নম্বর কোথায় পাব",
    
    # Land
    "জমির দলিল কিভাবে করব",
    "খতিয়ান কি",
    "পর্চা কিভাবে পাব",
    "জমির মালিকানা কিভাবে যাচাই করব",
    "ই-পর্চা কি",
    "জমির নামজারি করতে কি লাগে",
    
    # Education
    "এইচএসসি রেজাল্ট কবে দিবে",
    "বিশ্ববিদ্যালয়ে ভর্তি হতে কি লাগে",
    "অনার্স ভর্তি পরীক্ষা কবে",
    "প্রাইমারি স্কুলে ভর্তি কিভাবে করব",
    "মাদ্রাসা বোর্ডের রেজাল্ট কোথায় পাব",
    "সার্টিফিকেট সংশোধন করতে কি লাগে",
]


# ═══════════════════════════════════════════════════════════════════════════════
# OBVIOUS OOD: Clearly unrelated questions
# ═══════════════════════════════════════════════════════════════════════════════

OBVIOUS_OOD_QUESTIONS = [
    # Geography
    "বাংলাদেশের রাজধানী কোথায়",
    "ঢাকা থেকে চট্টগ্রাম কত কিলোমিটার",
    "সুন্দরবন কোথায় অবস্থিত",
    "কক্সবাজার সমুদ্র সৈকত কত লম্বা",
    "পদ্মা সেতু কত কিলোমিটার লম্বা",
    "বাংলাদেশে কয়টি বিভাগ আছে",
    "বাংলাদেশে কয়টি জেলা আছে",
    "বাংলাদেশের সর্বোচ্চ পর্বত কোনটি",
    "যমুনা নদী কোথা থেকে এসেছে",
    "চট্টগ্রাম বন্দর কোথায়",
    
    # History & Culture
    "বাংলাদেশের মুক্তিযুদ্ধ কবে হয়েছিল",
    "একুশে ফেব্রুয়ারি কি দিবস",
    "বিজয় দিবস কবে পালিত হয়",
    "বাংলাদেশের প্রথম রাষ্ট্রপতি কে ছিলেন",
    "পহেলা বৈশাখ কবে পালিত হয়",
    "রবীন্দ্রনাথ ঠাকুর কবে জন্মগ্রহণ করেন",
    "নজরুল ইসলাম কি লিখেছেন",
    "জাতীয় সংসদ ভবন কে ডিজাইন করেছেন",
    
    # Nature & Weather
    "আজকের আবহাওয়া কেমন",
    "বাংলাদেশের জাতীয় ফুল কি",
    "বাংলাদেশের জাতীয় পাখি কি",
    "কালবৈশাখী কখন হয়",
    "বন্যা কেন হয়",
    "ঘূর্ণিঝড় কি",
    "ভূমিকম্প কেন হয়",
    "গ্লোবাল ওয়ার্মিং কি",
    
    # Sports
    "বাংলাদেশের জাতীয় খেলা কি",
    "ক্রিকেট বিশ্বকাপ কবে হবে",
    "বাংলাদেশ দল কত পয়েন্টে আছে",
    "মেসি কোন দলে খেলেন",
    "ফুটবল বিশ্বকাপ কে জিতেছে",
    "অলিম্পিক কোথায় হবে",
    "সাকিব আল হাসান কত রান করেছেন",
    
    # Technology
    "কম্পিউটার কে আবিষ্কার করেন",
    "ইন্টারনেট কিভাবে কাজ করে",
    "মোবাইল ফোন কি ক্ষতিকর",
    "সামাজিক যোগাযোগ মাধ্যম কি",
    "ফেসবুক কে তৈরি করেছে",
    "গুগল কিভাবে কাজ করে",
    "এআই কি",
    "রোবট কিভাবে কাজ করে",
    "ইলেকট্রিক গাড়ি কি ভালো",
    "৫জি নেটওয়ার্ক কি",
    
    # Food & Health
    "ভাত খাওয়া কি স্বাস্থ্যকর",
    "ডায়াবেটিস কেন হয়",
    "করোনা ভাইরাস কি",
    "ভিটামিন সি কোন খাবারে আছে",
    "মাথা ব্যথা কেন হয়",
    "ঘুম না হলে কি করব",
    
    # Random/General
    "আজ কি বার",
    "এখন কয়টা বাজে",
    "রান্না কিভাবে শিখব",
    "ইংরেজি কিভাবে শিখব",
    "চাকরি কোথায় পাব",
    "বিয়ে কিভাবে করব",
    "টাকা কিভাবে জমাব",
    "ব্যবসা কিভাবে শুরু করব",
]


def generate_template_negatives(
    source_questions: List[str],
    max_negatives: int = 2000
) -> List[str]:
    """
    Generate subtle OOD by replacing NID terms in source questions.
    """
    logger.info("Generating template-based subtle OOD questions...")
    
    negatives = []
    used_negatives: Set[str] = set()
    
    for question in tqdm(source_questions, desc="Template generation"):
        for source_term, replacements in SUBTLE_OOD_TEMPLATES:
            if source_term.lower() in question.lower():
                for replacement in replacements:
                    negative = re.sub(
                        re.escape(source_term),
                        replacement,
                        question,
                        flags=re.IGNORECASE
                    )
                    
                    if negative != question and negative not in used_negatives:
                        negatives.append(negative)
                        used_negatives.add(negative)
                        
                        if len(negatives) >= max_negatives:
                            logger.info(f"Generated {len(negatives)} template negatives")
                            return negatives
    
    logger.info(f"Generated {len(negatives)} template negatives")
    return negatives


def prepare_domain_eval_dataset(
    output_path: Path,
    subtle_ood_count: int = 1500,
    obvious_ood_count: int = 800,
    force: bool = False
) -> pd.DataFrame:
    """
    Prepare domain classifier evaluation dataset with 3 categories.
    """
    if output_path.exists() and not force:
        logger.info(f"Dataset already exists: {output_path}")
        logger.info("Use --force to regenerate")
        return pd.read_csv(output_path)
    
    project_root = Path(__file__).parent.parent
    
    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 1: Load In-Domain Questions from sts_eval_updated.csv
    # ═══════════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("PHASE 1: Loading In-Domain Questions")
    logger.info("=" * 60)
    
    eval_csv = project_root / "full_dataset" / "evaluation" / "sts_eval_updated.csv"
    df_eval = pd.read_csv(eval_csv, encoding='utf-8')
    
    in_domain_questions = df_eval['question'].apply(preprocess_question).tolist()
    in_domain_set = set(in_domain_questions)
    
    logger.info(f"Loaded {len(in_domain_questions)} in-domain questions")
    
    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 2: Generate Subtle OOD (template-based + predefined)
    # ═══════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 2: Generating Subtle OOD Questions")
    logger.info("=" * 60)
    
    subtle_ood = []
    
    # 2a. Predefined subtle OOD questions
    predefined_subtle = [preprocess_question(q) for q in SUBTLE_OOD_QUESTIONS]
    predefined_subtle = [q for q in predefined_subtle if q not in in_domain_set and len(q) > 5]
    subtle_ood.extend(predefined_subtle)
    logger.info(f"  Predefined subtle OOD: {len(predefined_subtle)}")
    
    # 2b. Template-generated subtle OOD from eval questions
    template_subtle = generate_template_negatives(
        in_domain_questions, 
        max_negatives=subtle_ood_count - len(predefined_subtle) + 200
    )
    template_subtle = [q for q in template_subtle if q not in in_domain_set and len(q) > 5]
    subtle_ood.extend(template_subtle)
    logger.info(f"  Template-generated subtle OOD: {len(template_subtle)}")
    
    # Deduplicate and sample
    subtle_ood = list(set(subtle_ood))
    if len(subtle_ood) > subtle_ood_count:
        subtle_ood = random.sample(subtle_ood, subtle_ood_count)
    
    logger.info(f"Total subtle OOD: {len(subtle_ood)}")
    
    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 3: Generate Obvious OOD
    # ═══════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 3: Generating Obvious OOD Questions")
    logger.info("=" * 60)
    
    obvious_ood = [preprocess_question(q) for q in OBVIOUS_OOD_QUESTIONS]
    obvious_ood = [q for q in obvious_ood if q not in in_domain_set and len(q) > 5]
    
    # Sample if needed
    if len(obvious_ood) > obvious_ood_count:
        obvious_ood = random.sample(obvious_ood, obvious_ood_count)
    
    logger.info(f"Total obvious OOD: {len(obvious_ood)}")
    
    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 4: Create Final Dataset
    # ═══════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 4: Creating Final Dataset")
    logger.info("=" * 60)
    
    data = []
    
    # In-domain (label=1)
    for q in in_domain_questions:
        data.append({'question': q, 'label': 1, 'category': 'in_domain'})
    
    # Subtle OOD (label=0)
    for q in subtle_ood:
        data.append({'question': q, 'label': 0, 'category': 'subtle_ood'})
    
    # Obvious OOD (label=0)
    for q in obvious_ood:
        data.append({'question': q, 'label': 0, 'category': 'obvious_ood'})
    
    df = pd.DataFrame(data)
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8')
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION DATASET CREATED")
    logger.info("=" * 60)
    logger.info(f"Output: {output_path}")
    logger.info(f"Total samples: {len(df)}")
    logger.info(f"  In-domain:   {(df['category'] == 'in_domain').sum()}")
    logger.info(f"  Subtle OOD:  {(df['category'] == 'subtle_ood').sum()}")
    logger.info(f"  Obvious OOD: {(df['category'] == 'obvious_ood').sum()}")
    
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Prepare domain classifier evaluation dataset"
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path(__file__).parent.parent / "full_dataset" / "evaluation" / "domain_eval.csv",
        help="Output CSV path"
    )
    parser.add_argument(
        '--subtle-ood',
        type=int,
        default=1500,
        help="Number of subtle OOD samples (default: 1500)"
    )
    parser.add_argument(
        '--obvious-ood',
        type=int,
        default=800,
        help="Number of obvious OOD samples (default: 800)"
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help="Overwrite existing dataset"
    )
    
    args = parser.parse_args()
    
    prepare_domain_eval_dataset(
        output_path=args.output,
        subtle_ood_count=args.subtle_ood,
        obvious_ood_count=args.obvious_ood,
        force=args.force
    )


if __name__ == '__main__':
    main()
