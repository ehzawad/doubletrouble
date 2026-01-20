#!/usr/bin/env python3
"""
Multi-turn conversation state management for EC Bot
Handles form-like dialogues where bot collects info across multiple turns
Supports interruption handling and form resumption
"""

from typing import Optional, Dict, List, Any, Tuple, Literal
from loguru import logger
import unicodedata
import json
from pathlib import Path



FORM_GROUPS = {
    "foreign_resident": [
        # EXACTLY 9 specialized tags as per specification
        "foreign_resident_action_after_biometrics_new",
        "foreign_resident_card_picture_done__inquery_done_no_msg_new",
        "foreign_resident_card_picture_done_not_inquery_from_upzilla_new",
        "foreign_resident_card_registration_process",
        "foreign_resident_card_registration_query_country_limitation",
        "foreign_resident_card_registration_required_documents",
        "foreign_resident_multiple_registration_new",
        "foreign_resident_passport_expaired_card_registration_process",
        "nrb_application_status",
    ],
    # Add more form groups here as needed
}

# Flatten to tag -> group mapping for quick lookup
TAG_TO_FORM_GROUP = {}
for group_name, tags in FORM_GROUPS.items():
    for tag in tags:
        TAG_TO_FORM_GROUP[tag] = group_name

# Countries where foreign resident registration is available


APPROVED_COUNTRIES = {
    # Bengali country names -> Canonical mapping
    "সংযুক্ত আরব আমিরাত": "UAE",
    "আরব আমিরাত": "UAE",
    "আবুধাবি": "UAE",
    "দুবাই": "UAE",
    "মালয়েশিয়া": "Malaysia",
    "কুয়েত": "Kuwait",
    "কাতার": "Qatar",
    "দোহা": "Qatar",
    "যুক্তরাজ্য": "UK",
    "ইংল্যান্ড": "UK",
    "লন্ডন": "UK",
    "ব্রিটেন": "UK",
    "কানাডা": "Canada",
    "সৌদি আরব": "Saudi Arabia",
    "রিয়াদ": "Saudi Arabia",
    "জেদ্দা": "Saudi Arabia",
    "অস্ট্রেলিয়া": "Australia",
    "ইতালি": "Italy",

    # English country names -> Canonical mapping (case-insensitive matching in detect_country)
    # UAE variants
    "uae": "UAE",
    "united arab emirates": "UAE",
    "emirates": "UAE",
    "dubai": "UAE",
    "abu dhabi": "UAE",
    "abudhabi": "UAE",

    # Malaysia
    "malaysia": "Malaysia",

    # Kuwait
    "kuwait": "Kuwait",

    # Qatar variants
    "qatar": "Qatar",
    "doha": "Qatar",

    # UK variants
    "uk": "UK",
    "united kingdom": "UK",
    "britain": "UK",
    "england": "UK",
    "london": "UK",
    "manchester": "UK",
    "birmingham": "UK",

    # Canada variants
    "canada": "Canada",
    "ottawa": "Canada",
    "toronto": "Canada",

    # Saudi Arabia variants
    "saudi arabia": "Saudi Arabia",
    "saudi": "Saudi Arabia",
    "ksa": "Saudi Arabia",
    "riyadh": "Saudi Arabia",
    "jeddah": "Saudi Arabia",

    # Australia variants
    "australia": "Australia",
    "canberra": "Australia",
    "sydney": "Australia",

    # Italy variants
    "italy": "Italy",
    "rome": "Italy",
    "milan": "Italy",
}

# Common unapproved countries (for better error handling)
COMMON_COUNTRIES = {
    # Bengali country names (not in approved list)
    # Bangladesh (home country)
    "বাংলাদেশ": "Bangladesh",

    # South Asia
    "ভারত": "India",
    "পাকিস্তান": "Pakistan",
    "নেপাল": "Nepal",
    "শ্রীলংকা": "Sri Lanka",
    "আফগানিস্তান": "Afghanistan",
    "ভুটান": "Bhutan",
    "মালদ্বীপ": "Maldives",

    # Southeast Asia
    "থাইল্যান্ড": "Thailand",
    "সিঙ্গাপুর": "Singapore",
    "মালয়েশিয়া": "Malaysia",
    "ইন্দোনেশিয়া": "Indonesia",
    "ভিয়েতনাম": "Vietnam",
    "ফিলিপাইন": "Philippines",
    "মিয়ানমার": "Myanmar",
    "কম্বোডিয়া": "Cambodia",
    "লাওস": "Laos",
    "ব্রুনাই": "Brunei",

    # East Asia
    "চীন": "China",
    "জাপান": "Japan",
    "দক্ষিণ কোরিয়া": "South Korea",
    "উত্তর কোরিয়া": "North Korea",
    "তাইওয়ান": "Taiwan",
    "মঙ্গোলিয়া": "Mongolia",
    "হংকং": "Hong Kong",

    # Middle East
    "সৌদি আরব": "Saudi Arabia",
    "সংযুক্ত আরব আমিরাত": "UAE",
    "আমিরাত": "UAE",
    "কুয়েত": "Kuwait",
    "কাতার": "Qatar",
    "ওমান": "Oman",
    "বাহরাইন": "Bahrain",
    "ইরান": "Iran",
    "ইরাক": "Iraq",
    "ইসরায়েল": "Israel",
    "জর্ডান": "Jordan",
    "লেবানন": "Lebanon",
    "সিরিয়া": "Syria",
    "ইয়েমেন": "Yemen",
    "তুরস্ক": "Turkey",

    # Europe
    "যুক্তরাজ্য": "United Kingdom",
    "ইংল্যান্ড": "United Kingdom",
    "জার্মানি": "Germany",
    "ফ্রান্স": "France",
    "ইতালি": "Italy",
    "স্পেন": "Spain",
    "নেদারল্যান্ডস": "Netherlands",
    "বেলজিয়াম": "Belgium",
    "সুইজারল্যান্ড": "Switzerland",
    "অস্ট্রিয়া": "Austria",
    "সুইডেন": "Sweden",
    "নরওয়ে": "Norway",
    "ডেনমার্ক": "Denmark",
    "ফিনল্যান্ড": "Finland",
    "পোল্যান্ড": "Poland",
    "পর্তুগাল": "Portugal",
    "গ্রিস": "Greece",
    "রাশিয়া": "Russia",
    "ইউক্রেন": "Ukraine",
    "রোমানিয়া": "Romania",
    "চেক প্রজাতন্ত্র": "Czech Republic",
    "হাঙ্গেরি": "Hungary",
    "আয়ারল্যান্ড": "Ireland",

    # Americas
    "যুক্তরাষ্ট্র": "USA",
    "আমেরিকা": "USA",
    "কানাডা": "Canada",
    "মেক্সিকো": "Mexico",
    "ব্রাজিল": "Brazil",
    "আর্জেন্টিনা": "Argentina",
    "চিলি": "Chile",
    "কলম্বিয়া": "Colombia",
    "পেরু": "Peru",
    "ভেনিজুয়েলা": "Venezuela",

    # Africa
    "মিসর": "Egypt",
    "দক্ষিণ আফ্রিকা": "South Africa",
    "নাইজেরিয়া": "Nigeria",
    "কেনিয়া": "Kenya",
    "ইথিওপিয়া": "Ethiopia",
    "মরক্কো": "Morocco",
    "আলজেরিয়া": "Algeria",
    "তিউনিসিয়া": "Tunisia",
    "লিবিয়া": "Libya",
    "সুদান": "Sudan",

    # Oceania
    "অস্ট্রেলিয়া": "Australia",
    "নিউজিল্যান্ড": "New Zealand",

    # English country names (lowercase)
    "bangladesh": "Bangladesh",
    "india": "India",
    "pakistan": "Pakistan",
    "nepal": "Nepal",
    "sri lanka": "Sri Lanka",
    "afghanistan": "Afghanistan",
    "bhutan": "Bhutan",
    "maldives": "Maldives",
    "thailand": "Thailand",
    "singapore": "Singapore",
    "malaysia": "Malaysia",
    "indonesia": "Indonesia",
    "vietnam": "Vietnam",
    "philippines": "Philippines",
    "myanmar": "Myanmar",
    "cambodia": "Cambodia",
    "laos": "Laos",
    "brunei": "Brunei",
    "china": "China",
    "japan": "Japan",
    "south korea": "South Korea",
    "north korea": "North Korea",
    "taiwan": "Taiwan",
    "mongolia": "Mongolia",
    "hong kong": "Hong Kong",
    "saudi arabia": "Saudi Arabia",
    "uae": "UAE",
    "kuwait": "Kuwait",
    "qatar": "Qatar",
    "oman": "Oman",
    "bahrain": "Bahrain",
    "iran": "Iran",
    "iraq": "Iraq",
    "israel": "Israel",
    "jordan": "Jordan",
    "lebanon": "Lebanon",
    "syria": "Syria",
    "yemen": "Yemen",
    "turkey": "Turkey",
    "united kingdom": "United Kingdom",
    "uk": "United Kingdom",
    "england": "United Kingdom",
    "germany": "Germany",
    "france": "France",
    "italy": "Italy",
    "spain": "Spain",
    "netherlands": "Netherlands",
    "belgium": "Belgium",
    "switzerland": "Switzerland",
    "austria": "Austria",
    "sweden": "Sweden",
    "norway": "Norway",
    "denmark": "Denmark",
    "finland": "Finland",
    "poland": "Poland",
    "portugal": "Portugal",
    "greece": "Greece",
    "russia": "Russia",
    "ukraine": "Ukraine",
    "romania": "Romania",
    "czech republic": "Czech Republic",
    "hungary": "Hungary",
    "ireland": "Ireland",
    "usa": "USA",
    "america": "USA",
    "united states": "USA",
    "canada": "Canada",
    "mexico": "Mexico",
    "brazil": "Brazil",
    "argentina": "Argentina",
    "chile": "Chile",
    "colombia": "Colombia",
    "peru": "Peru",
    "venezuela": "Venezuela",
    "egypt": "Egypt",
    "south africa": "South Africa",
    "nigeria": "Nigeria",
    "kenya": "Kenya",
    "ethiopia": "Ethiopia",
    "morocco": "Morocco",
    "algeria": "Algeria",
    "tunisia": "Tunisia",
    "libya": "Libya",
    "sudan": "Sudan",
    "australia": "Australia",
    "new zealand": "New Zealand",
}

# Load consulate information from JSON file
def load_consulate_info() -> Dict[str, Dict[str, str]]:
    """Load consulate information from JSON file"""
    json_path = Path(__file__).parent.parent / "full_dataset" / "config" / "consulate_info.json"
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load consulate_info.json: {e}")
        return {}

CONSULATE_INFO_JSON = load_consulate_info()

# Map canonical country names (used in detect_country) to JSON keys
CANONICAL_TO_JSON_KEY = {
    "UAE": "UAE",
    "Malaysia": "Malaysia",
    "Kuwait": "Kuwait",
    "Qatar": "Qatar",
    "UK": "United Kingdom",
    "Canada": "Canada",
    "Saudi Arabia": "Saudi Arabia",
    "Australia": "Australia",
    "Italy": "Italy",
}



FormState = Literal["none", "form_just_got_active", "form_in_progress"]


def get_form_group(tag: str) -> Optional[str]:
    """Get form group name for a tag"""
    return TAG_TO_FORM_GROUP.get(tag)


def is_form_tag(tag: str) -> bool:
    """Check if tag belongs to any form group"""
    return tag in TAG_TO_FORM_GROUP


def get_form_state(messages: List[Dict[str, Any]]) -> Tuple[FormState, Optional[str], Optional[str], Optional[str]]:
    """
    Determine current form state from message history using TAG-BASED tracking

    Returns:
        (state, form_group, form_tag, original_question):
        - state: "none", "form_just_got_active", "first_interruption", or "second_interruption"
        - form_group: The form group name (e.g., "foreign_resident")
        - form_tag: The specific tag from the last assistant message
        - original_question: Original user question that started the form
    """
    if len(messages) < 1:
        return "none", None, None, None

    # Get last assistant message
    assistant_msgs = [m for m in messages if m.get("role") == "assistant"]
    if not assistant_msgs:
        return "none", None, None, None

    last_assistant = assistant_msgs[-1]
    last_tag = last_assistant.get("tag")

    # Check for interruption tags (foreign_resident_first_interruption, foreign_resident_second_interruption)
    if last_tag == "foreign_resident_first_interruption":
        # Form is in first interruption state - waiting for country (second attempt)
        logger.debug(f"[STATE] First interruption: tag={last_tag}")
        # Find original form tag by searching backwards
        for i in range(len(messages) - 2, -1, -1):
            msg = messages[i]
            if msg.get("role") == "assistant":
                msg_tag = msg.get("tag")
                form_group = get_form_group(msg_tag)
                if form_group == "foreign_resident":
                    if i > 0 and messages[i-1].get("role") == "user":
                        original_q = messages[i-1].get("content", "")
                        return "first_interruption", "foreign_resident", msg_tag, original_q
                    break
        # Fallback if we can't find original tag
        return "first_interruption", "foreign_resident", last_tag, ""

    if last_tag == "foreign_resident_second_interruption":
        # Form closed after second interruption
        logger.debug(f"[STATE] Second interruption - form closed: tag={last_tag}")
        return "none", None, None, None

    # Check for country-specific consulate tags (form completion)
    if last_tag and last_tag.startswith("foreign_resident_consulate_info_"):
        # Form completed with consulate info
        logger.debug(f"[STATE] Form completed with consulate info: tag={last_tag}")
        return "none", None, None, None

    # Check for form group tags (one of the 9 specialized tags)
    form_group = get_form_group(last_tag)
    if form_group == "foreign_resident":
        # One of the 9 form tags - form just got active
        logger.debug(f"[STATE] Form just got active: group={form_group}, tag={last_tag}")
        # Get original user question
        if len(messages) >= 2 and messages[-2].get("role") == "user":
            original_q = messages[-2].get("content", "")
            return "form_just_got_active", form_group, last_tag, original_q
        return "form_just_got_active", form_group, last_tag, ""

    # No active form
    return "none", None, None, None


def normalize_text(text: str) -> str:
    """
    Normalize Unicode text for robust matching
    Handles different Unicode representations (NFC/NFD) and whitespace
    """
    # Normalize to NFC (Canonical Composition)
    normalized = unicodedata.normalize('NFC', text)
    # Strip leading/trailing whitespace
    normalized = normalized.strip()
    return normalized


def detect_country(text: str) -> Optional[str]:
    """
    Detect country name in user input with robust Unicode handling

    Supports BOTH Bengali and English country names:
    - Bengali: Exact substring match (Unicode NFC normalized)
    - English: Case-insensitive substring match (e.g., "Canada", "CANADA", "canada" all match)

    Priority: Returns FIRST approved country found
    If multiple countries mentioned, returns first match (dict iteration order)

    Args:
        text: User input (cleaned) - can be Bengali, English, or mixed

    Returns:
        Canonical country name (e.g., "UAE", "Malaysia", "UK") or None

    Examples:
        >>> detect_country("I am in Canada")  # English
        'Canada'
        >>> detect_country("কানাডা থেকে")  # Bengali
        'Canada'
        >>> detect_country("MALAYSIA embassy")  # English case-insensitive
        'Malaysia'
        >>> detect_country("UAE থেকে ভোটার নিবন্ধন")  # Mixed
        'UAE'
    """
    # Normalize input text
    text_normalized = normalize_text(text)
    text_lower = text_normalized.lower()

    logger.debug(f"[COUNTRY DETECT] Input: '{text}' (len={len(text)})")
    logger.debug(f"[COUNTRY DETECT] Normalized: '{text_normalized}' (len={len(text_normalized)})")
    logger.debug(f"[COUNTRY DETECT] Checking against {len(APPROVED_COUNTRIES)} countries...")

    # Collect ALL matches first (to detect multiple countries)
    matches = []
    for country_variant, canonical in APPROVED_COUNTRIES.items():
        country_normalized = normalize_text(country_variant).lower()

        if country_normalized in text_lower:
            matches.append((country_variant, canonical))
            logger.trace(f"[COUNTRY DETECT]  MATCH: '{country_variant}' in '{text}' -> {canonical}")
        else:
            logger.trace(f"[COUNTRY DETECT]  No match: '{country_variant}' not in '{text}'")

    # Handle results
    if len(matches) == 0:
        logger.warning(f"[COUNTRY DETECT]  NO MATCH: '{text}' doesn't contain any approved country")
        return None
    elif len(matches) == 1:
        country_variant, canonical = matches[0]
        logger.success(f"[COUNTRY DETECT]  MATCH: '{country_variant}' -> {canonical}")
        return canonical
    else:
        # Multiple countries found - return first match
        country_variant, canonical = matches[0]
        logger.warning(f"[COUNTRY DETECT]  MULTIPLE COUNTRIES: {[m[1] for m in matches]}")
        logger.warning(f"[COUNTRY DETECT] Returning first match: '{country_variant}' -> {canonical}")
        return canonical


def detect_any_country(text: str) -> bool:
    """
    Check if user input contains ANY country name (approved or unapproved)
    Used to distinguish between "unapproved country" vs "not a country at all"

    Args:
        text: User input (cleaned)

    Returns:
        True if any country detected, False otherwise
    """
    # Normalize input text
    text_normalized = normalize_text(text)
    text_lower = text_normalized.lower()

    # Check approved countries first
    for country_variant in APPROVED_COUNTRIES.keys():
        country_normalized = normalize_text(country_variant).lower()
        if country_normalized in text_lower:
            return True

    # Check common unapproved countries
    for country_variant in COMMON_COUNTRIES.keys():
        country_normalized = normalize_text(country_variant).lower()
        if country_normalized in text_lower:
            logger.info(f"[COUNTRY DETECT] Found unapproved country: '{country_variant}'")
            return True

    return False


def get_country_bangla_name(canonical: str) -> str:
    """Get Bangla display name for canonical country"""
    reverse_map = {
        "UAE": "সংযুক্ত আরব আমিরাত",
        "Malaysia": "মালয়েশিয়া",
        "Kuwait": "কুয়েত",
        "Qatar": "কাতার",
        "UK": "যুক্তরাজ্য",
        "Canada": "কানাডা",
        "Saudi Arabia": "সৌদি আরব",
        "Australia": "অস্ট্রেলিয়া",
        "Italy": "ইতালি",
    }
    return reverse_map.get(canonical, canonical)


def country_to_tag_suffix(canonical_country: str) -> str:
    """
    Convert canonical country name to tag suffix for IVR system

    Args:
        canonical_country: "Kuwait", "Qatar", "UAE", "Saudi Arabia", etc.

    Returns:
        Lowercase suffix: "kuwait", "qatar", "uae", "saudi_arabia", etc.

    Examples:
        >>> country_to_tag_suffix("Kuwait")
        'kuwait'
        >>> country_to_tag_suffix("Saudi Arabia")
        'saudi_arabia'
        >>> country_to_tag_suffix("UAE")
        'uae'
    """
    country_mapping = {
        "Kuwait": "kuwait",
        "Qatar": "qatar",
        "Malaysia": "malaysia",
        "UAE": "uae",
        "Saudi Arabia": "saudi_arabia",
        "UK": "uk",
        "Italy": "italy",
        "Australia": "australia",
        "Canada": "canada"
    }
    return country_mapping.get(canonical_country, canonical_country.lower().replace(" ", "_"))


def add_locative_case(country_name: str) -> str:
    """
    Add Bengali locative case marker (এ/য়ে/তে) to country name

    Rules:
    - Ends with vowel sound -> add য়ে
    - Ends with consonant -> add এ

    Args:
        country_name: Country name in Bengali

    Returns:
        Country name with locative case marker
    """
    # Bengali vowel characters (including kar marks)
    vowels = ['া', 'ি', 'ী', 'ু', 'ূ', 'ে', 'ৈ', 'ো', 'ৌ', 'অ', 'আ', 'ই', 'ঈ', 'উ', 'ঊ', 'এ', 'ঐ', 'ও', 'ঔ']

    # Check last character
    if country_name and country_name[-1] in vowels:
        return country_name + "য়ে"
    else:
        return country_name + "ে"


def format_consulate_info(canonical_country: str) -> str:
    """
    Format consulate information for a country

    Handles single office or multiple offices gracefully

    Args:
        canonical_country: Canonical country name (e.g., "UK", "UAE")

    Returns:
        Formatted Bengali text with consulate information
    """
    # Get JSON key for this country
    json_key = CANONICAL_TO_JSON_KEY.get(canonical_country)
    if not json_key:
        logger.error(f"No JSON key mapping for canonical country: {canonical_country}")
        return "কনস্যুলেট তথ্য পাওয়া যায়নি।"

    # Get consulate data from JSON
    consulate_data = CONSULATE_INFO_JSON.get(json_key, {})
    if not consulate_data:
        logger.error(f"No consulate data found for JSON key: {json_key}")
        return "কনস্যুলেট তথ্য পাওয়া যায়নি।"

    # Get country name in Bengali with locative case
    country_bangla = get_country_bangla_name(canonical_country)
    country_locative = add_locative_case(country_bangla)

    # Format based on number of offices
    offices = list(consulate_data.items())
    num_offices = len(offices)

    if num_offices == 1:
        # Single office - simple format
        office_name, address = offices[0]
        return f"{country_locative} বাংলাদেশ দূতাবাসের ঠিকানা:\n{address}"

    else:
        # Multiple offices - numbered list format
        # Bengali number words for counting
        bengali_numbers = {
            1: "১", 2: "২", 3: "৩", 4: "৪", 5: "৫",
            6: "৬", 7: "৭", 8: "৮", 9: "৯", 10: "১০"
        }

        # Number word in Bengali (for "X offices")
        num_word_map = {
            2: "দুইটি", 3: "তিনটি", 4: "চারটি", 5: "পাঁচটি"
        }
        num_word = num_word_map.get(num_offices, f"{num_offices}টি")

        result = f"{country_locative} বাংলাদেশের {num_word} অফিস রয়েছে:\n\n"

        for idx, (office_name, address) in enumerate(offices, 1):
            bengali_num = bengali_numbers.get(idx, str(idx))
            result += f"{bengali_num}. {address}\n\n"

        return result.strip()






def handle_foreign_resident_form(
    user_input: str,
    messages: List[Dict[str, Any]],
    state: FormState,
    current_rag_result: Optional[Dict[str, Any]] = None,
    country_detector=None
) -> Optional[Dict[str, Any]]:
    """
    Handle foreign resident registration form flow using TAG-BASED state tracking

    States (determined by last assistant tag):
    - form_just_got_active: One of the 9 form tags triggered, waiting for country (first attempt)
    - first_interruption: User failed to provide country once, waiting for country (second attempt)

    Returns tag-based responses for IVR system:
    - Country detected: foreign_resident_consulate_info_<country>
    - First failure: foreign_resident_first_interruption
    - Second failure: foreign_resident_second_interruption (closes form)

    Args:
        user_input: Cleaned user input
        messages: Message history
        state: Current form state ("form_just_got_active" or "first_interruption")
        current_rag_result: Full RAG result dict from MAIN RAG (not used in new flow)
        country_detector: Not used in new flow (kept for backwards compatibility)

    Returns:
        Response dict if form should be handled, None otherwise
    """

    if state not in ("form_just_got_active", "first_interruption"):
        return None

    # Log form state for debugging
    state_info, active_group, active_tag, orig_q = get_form_state(messages)
    logger.info(f"[FORM HANDLER] ═══════════════════════════════════════════")
    logger.info(f"[FORM HANDLER] State: {state}")
    logger.info(f"[FORM HANDLER] Form Group: {active_group}")
    logger.info(f"[FORM HANDLER] Form Tag: {active_tag}")
    logger.info(f"[FORM HANDLER] User Input: '{user_input}'")
    logger.info(f"[FORM HANDLER] ═══════════════════════════════════════════")

    # Try to detect country in user input
    detected_country = detect_country(user_input)
    logger.info(f"[COUNTRY INPUT] Detected country: {detected_country}")

    if detected_country:
        # SUCCESS: Country detected
        country_bangla = get_country_bangla_name(detected_country)
        consulate_info = format_consulate_info(detected_country)

        # Generate country-specific tag for IVR system
        country_tag_suffix = country_to_tag_suffix(detected_country)
        response_tag = f"foreign_resident_consulate_info_{country_tag_suffix}"

        logger.success(f"[FORM COMPLETE] Country '{detected_country}' -> Tag: {response_tag}")

        return {
            "question": f"প্রবাসী নিবন্ধন - {country_bangla}",
            "answer": consulate_info,
            "tag": response_tag,
            "score": 1.0,
            "form_completed": True  # For internal use only, not sent to client
        }

    # Check if user mentioned an unapproved country
    if detect_any_country(user_input):
        # UNAPPROVED COUNTRY -> No consulate available
        logger.info(f"[FORM COMPLETE] Unapproved country detected -> No consulate")

        return {
            "question": "প্রবাসী নিবন্ধন - অসমর্থিত দেশ",
            "answer": "আপনি যে দেশে বসবাস করছেন, সেখানে কনস্যুলেট অফিস নেই।",
            "tag": "foreign_resident_no_consulate",
            "score": 1.0,
            "form_completed": True
        }

    # FAILURE: No country detected
    if state == "form_just_got_active":
        # First failure - return first interruption tag
        logger.info(f"[FORM HANDLER] First interruption - no country detected")

        return {
            "question": "প্রবাসী নিবন্ধন - প্রথম বিরতি",
            "answer": "আপনি কোন দেশ থেকে ভোটার নিবন্ধন করতে চাচ্ছেন? সেটা বলেন।",
            "tag": "foreign_resident_first_interruption",
            "score": 1.0,
            "form_completed": False  # Form still active
        }

    elif state == "first_interruption":
        # Second failure - close form with second interruption tag
        logger.warning(f"[FORM HANDLER] Second interruption - closing form")

        return {
            "question": "প্রবাসী নিবন্ধন - দ্বিতীয় বিরতি",
            "answer": "আপনি কোন দেশ থেকে ভোটার নিবন্ধন করতে চাচ্ছেন? সেটা আমি বুঝতে পারি নি",
            "tag": "foreign_resident_second_interruption",
            "score": 1.0,
            "form_completed": True  # Close form
        }

    return None


def process_multi_turn_query(
    user_input: str,
    messages: List[Dict[str, Any]],
    current_rag_result: Optional[Dict[str, Any]] = None,
    country_detector=None
) -> Optional[Dict[str, Any]]:
    """
    Main entry point for multi-turn query processing

    Args:
        user_input: Cleaned user input
        messages: Full conversation history (EXCLUDING current user message)
        current_rag_result: Full RAG result dict from main RAG
        country_detector: CountryDetectionRAG instance (separate pipeline)

    Returns:
        Response dict if multi-turn handling applies, None for normal RAG
    """

    if not messages:
        return None

    state, form_group, form_tag, original_question = get_form_state(messages)

    if state == "none":
        logger.debug("[MULTI-TURN] No active form state")
        return None

    logger.info(f"[FORM START] State={state}, group={form_group}, tag={form_tag}")

    # Dispatch to appropriate form group handler
    if form_group == "foreign_resident":
        response = handle_foreign_resident_form(
            user_input, 
            messages, 
            state, 
            current_rag_result,
            country_detector
        )

        if response:
            logger.info(f"[FORM END] Handled: {response['tag']}")

        return response



    logger.warning(f"[FORM] No handler for group: {form_group}")
    return None


def should_append_followup(tag: str, messages: List[Dict[str, Any]]) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    Check if a follow-up question should be APPENDED to the RAG answer

    Args:
        tag: Response tag from RAG
        messages: Message history (to check if already in form)

    Returns:
        Tuple of (follow-up text or None, metadata dict to add to message)
    """

    form_group = get_form_group(tag)

    if not form_group:
        return None, {}

    # Check if we're already in an active form
    state, active_form_group, active_form_tag, _ = get_form_state(messages)

    if state in ("form_in_progress", "form_just_got_active") and active_form_group == form_group:
        # During form_in_progress: ANY question (same or different tag) is an interruption
        # Don't append country question - interruption_confirm will be appended instead
        logger.debug(f"[FOLLOWUP SKIP] Already in form (state={state}), no follow-up needed")
        return None, {}

    # This is first time entering form group
    if form_group == "foreign_resident":
        logger.info(f"[FOLLOWUP APPEND] Appending country question for tag: {tag}")
        # IVR only needs the tag - no metadata required
        return " আপনি কোন দেশ থেকে ভোটার নিবন্ধন করতে চাচ্ছেন?", {}

    # Add more form group follow-ups here

    return None, {}


