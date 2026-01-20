#!/usr/bin/env python3
"""
Test script for English country name detection
Tests the updated detect_country() function with various English inputs
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from e5.multi_turn_state import detect_country

def test_case(input_text: str, expected: str, description: str):
    """Test a single case"""
    result = detect_country(input_text)
    status = "[OK]" if result == expected else "[X]"
    print(f"{status} {description}")
    print(f"   Input: '{input_text}'")
    print(f"   Expected: {expected}")
    print(f"   Got: {result}")
    if result != expected:
        print(f"   [ERROR] MISMATCH!")
    print()
    return result == expected

def main():
    print("\n" + "="*80)
    print(" ENGLISH COUNTRY NAME DETECTION TESTS ".center(80))
    print("="*80 + "\n")

    passed = 0
    failed = 0

    # Test 1: Canonical English names (various cases)
    print("┌─ Test Group 1: Canonical Names (Case Variations) ─────────────────┐\n")

    if test_case("Canada", "Canada", "Test 1.1: Canonical 'Canada'"):
        passed += 1
    else:
        failed += 1

    if test_case("CANADA", "Canada", "Test 1.2: Uppercase 'CANADA'"):
        passed += 1
    else:
        failed += 1

    if test_case("canada", "Canada", "Test 1.3: Lowercase 'canada'"):
        passed += 1
    else:
        failed += 1

    if test_case("Malaysia", "Malaysia", "Test 1.4: 'Malaysia'"):
        passed += 1
    else:
        failed += 1

    if test_case("MALAYSIA", "Malaysia", "Test 1.5: Uppercase 'MALAYSIA'"):
        passed += 1
    else:
        failed += 1

    if test_case("UK", "UK", "Test 1.6: 'UK'"):
        passed += 1
    else:
        failed += 1

    if test_case("uk", "UK", "Test 1.7: Lowercase 'uk'"):
        passed += 1
    else:
        failed += 1

    # Test 2: English variants
    print("┌─ Test Group 2: English Variants ──────────────────────────────────┐\n")

    if test_case("United Kingdom", "UK", "Test 2.1: 'United Kingdom'"):
        passed += 1
    else:
        failed += 1

    if test_case("Britain", "UK", "Test 2.2: 'Britain'"):
        passed += 1
    else:
        failed += 1

    if test_case("England", "UK", "Test 2.3: 'England'"):
        passed += 1
    else:
        failed += 1

    if test_case("United Arab Emirates", "UAE", "Test 2.4: 'United Arab Emirates'"):
        passed += 1
    else:
        failed += 1

    if test_case("Emirates", "UAE", "Test 2.5: 'Emirates'"):
        passed += 1
    else:
        failed += 1

    if test_case("Saudi Arabia", "Saudi Arabia", "Test 2.6: 'Saudi Arabia'"):
        passed += 1
    else:
        failed += 1

    if test_case("Saudi", "Saudi Arabia", "Test 2.7: 'Saudi' (short form)"):
        passed += 1
    else:
        failed += 1

    if test_case("KSA", "Saudi Arabia", "Test 2.8: 'KSA' (abbreviation)"):
        passed += 1
    else:
        failed += 1

    # Test 3: City names (English)
    print("┌─ Test Group 3: English City Names ────────────────────────────────┐\n")

    if test_case("Dubai", "UAE", "Test 3.1: 'Dubai'"):
        passed += 1
    else:
        failed += 1

    if test_case("London", "UK", "Test 3.2: 'London'"):
        passed += 1
    else:
        failed += 1

    if test_case("Doha", "Qatar", "Test 3.3: 'Doha'"):
        passed += 1
    else:
        failed += 1

    if test_case("Riyadh", "Saudi Arabia", "Test 3.4: 'Riyadh'"):
        passed += 1
    else:
        failed += 1

    # Test 4: Sentences with English country names
    print("┌─ Test Group 4: Sentences with English Names ──────────────────────┐\n")

    if test_case("I am in Canada", "Canada", "Test 4.1: 'I am in Canada'"):
        passed += 1
    else:
        failed += 1

    if test_case("Living in UK", "UK", "Test 4.2: 'Living in UK'"):
        passed += 1
    else:
        failed += 1

    if test_case("MALAYSIA embassy address", "Malaysia", "Test 4.3: 'MALAYSIA embassy address'"):
        passed += 1
    else:
        failed += 1

    if test_case("I need Qatar consulate info", "Qatar", "Test 4.4: 'I need Qatar consulate info'"):
        passed += 1
    else:
        failed += 1

    # Test 5: Mixed language
    print("┌─ Test Group 5: Mixed Bengali + English ───────────────────────────┐\n")

    if test_case("Canada থেকে নিবন্ধন", "Canada", "Test 5.1: 'Canada থেকে নিবন্ধন'"):
        passed += 1
    else:
        failed += 1

    if test_case("আমি UK তে আছি", "UK", "Test 5.2: 'আমি UK তে আছি'"):
        passed += 1
    else:
        failed += 1

    if test_case("Dubai এ দূতাবাস", "UAE", "Test 5.3: 'Dubai এ দূতাবাস'"):
        passed += 1
    else:
        failed += 1

    # Test 6: Bengali names (should still work)
    print("┌─ Test Group 6: Bengali Names (Backward Compatibility) ────────────┐\n")

    if test_case("কানাডা", "Canada", "Test 6.1: 'কানাডা' (Bengali)"):
        passed += 1
    else:
        failed += 1

    if test_case("মালয়েশিয়া", "Malaysia", "Test 6.2: 'মালয়েশিয়া' (Bengali)"):
        passed += 1
    else:
        failed += 1

    if test_case("যুক্তরাজ্য", "UK", "Test 6.3: 'যুক্তরাজ্য' (Bengali)"):
        passed += 1
    else:
        failed += 1

    # Test 7: No match cases
    print("┌─ Test Group 7: No Match Cases ────────────────────────────────────┐\n")

    if test_case("USA", None, "Test 7.1: 'USA' (unapproved)"):
        passed += 1
    else:
        failed += 1

    if test_case("Germany", None, "Test 7.2: 'Germany' (unapproved)"):
        passed += 1
    else:
        failed += 1

    if test_case("Hello world", None, "Test 7.3: 'Hello world' (no country)"):
        passed += 1
    else:
        failed += 1

    # Summary
    print("\n" + "="*80)
    print(" SUMMARY ".center(80))
    print("="*80)
    print(f"\n[OK] Passed: {passed}")
    print(f"[X] Failed: {failed}")
    print(f"Total: {passed + failed}")
    print(f"\nSuccess Rate: {100 * passed / (passed + failed):.1f}%\n")

    if failed == 0:
        print("ALL TESTS PASSED!\n")
        return 0
    else:
        print(f"[ERROR] {failed} TEST(S) FAILED\n")
        return 1

if __name__ == "__main__":
    exit(main())
