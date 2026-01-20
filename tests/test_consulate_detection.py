#!/usr/bin/env python3
"""
Test script for consulate address binary classifier
Tests various scenarios to verify correct behavior
"""

import requests
import json
import time
import sys
from typing import Dict, Any

BASE_URL = "http://localhost:8002/ec_bot/"

def test_query(query: str, test_name: str, expected_behavior: str) -> Dict[str, Any]:
    """Send a test query and display results"""
    print("\n" + "="*80)
    print(f"TEST: {test_name}")
    print("="*80)
    print(f"Query: {query}")
    print(f"Expected: {expected_behavior}")
    print("-"*80)

    payload = {
        "question": query,
        "messages": "[]",
        "chat_id": f"test_{int(time.time())}"
    }

    try:
        response = requests.post(BASE_URL, json=payload, timeout=30)
        result = response.json()

        print(f"[+] Response Tag: {result['response_tag']}")
        print(f"[+] Probability: {result['probability']:.3f}")
        print(f"[+] Time Taken: {result['time_taken']:.3f}s")
        print(f"[+] Response Preview: {result['response'][:200]}...")

        return result
    except Exception as e:
        print(f"[-] ERROR: {e}")
        return {}


def main():
    print("\n" + "╔"+"="*78+"╗")
    print("║" + " CONSULATE ADDRESS BINARY CLASSIFIER - TEST SUITE ".center(78) + "║")
    print("╚"+"="*78+"╝")

    # ============================================================================
    # SCENARIO 1: Direct Consulate Address Queries (APPROVED COUNTRIES)
    # ============================================================================
    print("\n\n" + "┌"+"─"*78+"┐")
    print("│" + " SCENARIO 1: Direct Address Queries (Approved Countries) ".center(78) + "│")
    print("└"+"─"*78+"┘")

    test_query(
        "আমি কাতার থাকি। ভোটার নিবন্ধনের জন্য ঠিকানা প্রয়োজন",
        "Test 1.1: Qatar + Address Request",
        "Should return Qatar consulate address directly (bypass RAG)"
    )

    test_query(
        "সৌদি আরবে দূতাবাসের ঠিকানা কী?",
        "Test 1.2: Saudi Arabia Embassy Address",
        "Should return Saudi Arabia consulate addresses directly"
    )

    test_query(
        "আমি মালয়েশিয়ায় আছি, কনস্যুলেট অফিসের ঠিকানা দিন",
        "Test 1.3: Malaysia Consulate Location",
        "Should return Malaysia consulate address directly"
    )

    test_query(
        "যুক্তরাজ্যে বাংলাদেশ দূতাবাস কোথায়?",
        "Test 1.4: UK Embassy Location",
        "Should return UK consulate addresses (London, Manchester, Birmingham)"
    )

    test_query(
        "কানাডায় এম্বাসির ঠিকানা জানতে চাই",
        "Test 1.5: Canada Embassy Address",
        "Should return Canada consulate addresses (Ottawa, Toronto)"
    )

    # ============================================================================
    # SCENARIO 2: Unapproved Countries
    # ============================================================================
    print("\n\n" + "┌"+"─"*78+"┐")
    print("│" + " SCENARIO 2: Unapproved Countries ".center(78) + "│")
    print("└"+"─"*78+"┘")

    test_query(
        "আমি আমেরিকায় আছি, কনস্যুলেট কোথায়?",
        "Test 2.1: USA (Unapproved Country)",
        "Should return 'no consulate available' message"
    )

    test_query(
        "জার্মানিতে দূতাবাসের ঠিকানা প্রয়োজন",
        "Test 2.2: Germany (Unapproved Country)",
        "Should return 'no consulate available' message"
    )

    # ============================================================================
    # SCENARIO 3: Generic Consulate Queries (No Country Specified)
    # ============================================================================
    print("\n\n" + "┌"+"─"*78+"┐")
    print("│" + " SCENARIO 3: Generic Queries (No Country Mentioned) ".center(78) + "│")
    print("└"+"─"*78+"┘")

    test_query(
        "প্রবাসে দূতাবাসের ঠিকানা দিন",
        "Test 3.1: Generic Overseas Embassy Query",
        "Should fall back to RAG and ask 'Which country?' (one of 9 tags)"
    )

    test_query(
        "বিদেশে বাংলাদেশ দূতাবাস কোথায়?",
        "Test 3.2: Generic Bangladesh Embassy Abroad",
        "Should fall back to RAG and ask 'Which country?'"
    )

    # ============================================================================
    # SCENARIO 4: PROCESS/DOCUMENT Queries (Should NOT Trigger Classifier)
    # ============================================================================
    print("\n\n" + "┌"+"─"*78+"┐")
    print("│" + " SCENARIO 4: Process/Document Queries (NOT Address) ".center(78) + "│")
    print("└"+"─"*78+"┘")

    test_query(
        "প্রবাসে নিবন্ধন করতে কি কি লাগবে?",
        "Test 4.1: Overseas Registration Documents",
        "Should go to RAG and return foreign_resident_card_registration_required_documents"
    )

    test_query(
        "প্রবাসে ভোটার নিবন্ধনের প্রক্রিয়া কী?",
        "Test 4.2: Overseas Registration Process",
        "Should go to RAG and return foreign_resident_card_registration_process"
    )

    test_query(
        "কোন কোন দেশে প্রবাসী নিবন্ধন চালু আছে?",
        "Test 4.3: Which Countries Support Registration",
        "Should go to RAG and return foreign_resident_card_registration_query_country_limitation"
    )

    test_query(
        "বায়োমেট্রিক দেওয়ার পর কী করতে হবে?",
        "Test 4.4: After Biometrics Action",
        "Should go to RAG and return foreign_resident_action_after_biometrics_new"
    )

    # ============================================================================
    # SCENARIO 5: Edge Cases
    # ============================================================================
    print("\n\n" + "┌"+"─"*78+"┐")
    print("│" + " SCENARIO 5: Edge Cases & Potential Confusion ".center(78) + "│")
    print("└"+"─"*78+"┘")

    test_query(
        "আমি কাতার থাকি। আমার এনআইডি হারিয়ে গেছে",
        "Test 5.1: Qatar + Lost NID (NOT Address Query)",
        "Should NOT return consulate address! Should handle lost NID query"
    )

    test_query(
        "আমি কাতার থাকি। পাসপোর্টের মেয়াদ শেষ হলে কি করব?",
        "Test 5.2: Qatar + Passport Expiry Question",
        "Should NOT return consulate address! Should handle passport expiry"
    )

    test_query(
        "উপজেলা অফিসের ঠিকানা কী?",
        "Test 5.3: Domestic Office Address (Not Overseas)",
        "Should NOT trigger classifier! Should go to RAG for domestic help"
    )

    test_query(
        "কাতার",
        "Test 5.4: Just Country Name (No Context)",
        "? Unclear - might trigger or might not (depends on context check)"
    )

    # ============================================================================
    # SCENARIO 6: Multi-Country Queries
    # ============================================================================
    print("\n\n" + "┌"+"─"*78+"┐")
    print("│" + " SCENARIO 6: Multiple Countries in Query ".center(78) + "│")
    print("└"+"─"*78+"┘")

    test_query(
        "আমি কাতার এবং সৌদি আরবে থাকি। দূতাবাসের ঠিকানা দিন",
        "Test 6.1: Two Countries (Qatar + Saudi)",
        "Should return FIRST detected country (Qatar)"
    )

    # ============================================================================
    # Summary
    # ============================================================================
    print("\n\n" + "╔"+"="*78+"╗")
    print("║" + " TEST SUITE COMPLETE ".center(78) + "║")
    print("╚"+"="*78+"╝")
    print("\nReview the results above to verify classifier behavior.")
    print("\nKey Success Criteria:")
    print("  [+] Scenario 1: Direct consulate addresses for approved countries")
    print("  [+] Scenario 2: 'No consulate' message for unapproved countries")
    print("  [+] Scenario 3: Falls back to RAG when no country specified")
    print("  [+] Scenario 4: Process/document queries go to RAG (NOT classifier)")
    print("  [+] Scenario 5: Edge cases handled correctly (no false positives)")
    print("\n")


if __name__ == "__main__":
    # Check if server is running
    try:
        requests.get("http://localhost:8002/", timeout=3)
    except requests.exceptions.ConnectionError:
        print("ERROR: Server is not running. Start the server with:")
        print("  uvicorn main:app --host 0.0.0.0 --port 8002")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: Could not connect to server: {e}")
        sys.exit(1)

    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[!] Testing interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\n\n[-] FATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)