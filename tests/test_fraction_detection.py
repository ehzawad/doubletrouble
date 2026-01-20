"""
Test script for Context Detection (Fraction Handling) in Production
Tests the new feature integrated from previous-context-capture
"""
import requests
import json
import time
from pprint import pprint

API_URL = "http://localhost:8002/ec_bot/"

def print_section(title):
    """Print a formatted section header"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")

def make_request(question, messages, chat_id="frac_test"):
    """Make API request and return response"""
    payload = {
        "question": question,
        "messages": json.dumps(messages, ensure_ascii=False),
        "chat_id": chat_id
    }
    
    print(f"USER QUESTION: {question}")
    print(f"   Message history count: {len(messages)}")
    
    response = requests.post(API_URL, json=payload)
    result = response.json()
    
    print(f"BOT RESPONSE: {result.get('response', 'ERROR')[:200]}...")
    print(f"   Response tag: {result.get('response_tag')}")
    print(f"   Probability: {result.get('probability', 0):.4f}")
    print(f"   Is relevant: {result.get('is_relevant')}")
    
    return result

def test_fraction_with_context():
    """
    Test 1: Fragment question WITH previous context
    Should trigger context detection and find specific answer
    """
    print_section("TEST 1: Fragment WITH Context (Expected: SUCCESS)")
    
    messages = []
    
    # Turn 1: Ask about online correction
    print("TURN 1: Main question about online correction")
    print("-" * 80)
    result1 = make_request(
        "কোথায় গেলে আমি অনলাইনে এনআইডি সংশোধনের আবেদন করতে পারবো?",
        messages
    )
    
    messages = json.loads(result1['messages'])
    print(f"\n[OK] Context established: tag='{result1.get('response_tag')}'")
    
    time.sleep(1)
    
    # Turn 2: Ask fragment (should use context)
    print("\n\nTURN 2: Fragment question - should use context")
    print("-" * 80)
    result2 = make_request(
        "কি ডকুমেন্টস প্রয়োজন?",
        messages
    )
    
    print("\nRESULT:")
    print(f"   Previous tag: {result1.get('response_tag')}")
    print(f"   Fragment resolved to: {result2.get('response_tag')}")
    print(f"   Answer relevant: {result2.get('is_relevant')}")
    print(f"   [OK] PASS" if result2.get('is_relevant') else "   [X] FAIL")

def test_fraction_without_context():
    """
    Test 2: Fragment question WITHOUT previous context
    Should fallback gracefully
    """
    print_section("TEST 2: Fragment WITHOUT Context (Expected: FALLBACK)")
    
    messages = []
    
    print("Asking fragment as FIRST message (no context)")
    print("-" * 80)
    result = make_request(
        "কি ডকুমেন্টস প্রয়োজন?",
        messages
    )
    
    print("\nRESULT:")
    print(f"   No previous context")
    print(f"   Response tag: {result.get('response_tag')}")
    print(f"   Should trigger fallback: {not result.get('is_relevant')}")
    print(f"   [OK] PASS (fallback correct)" if not result.get('is_relevant') else "   [WARN] Unexpected high confidence")

def test_address_change_fee():
    """
    Test 3: Address change -> fee question
    Tests different category context
    """
    print_section("TEST 3: Address Change -> Fee Question")
    
    messages = []
    
    # Turn 1
    print("TURN 1: Address change question")
    print("-" * 80)
    result1 = make_request(
        "অনলাইনে ঠিকানা পরিবর্তন করার প্রক্রিয়া কী?",
        messages
    )
    
    messages = json.loads(result1['messages'])
    
    time.sleep(1)
    
    # Turn 2
    print("\n\nTURN 2: Fee question (fragment)")
    print("-" * 80)
    result2 = make_request(
        "কত টাকা লাগবে?",
        messages
    )
    
    print("\nRESULT:")
    print(f"   Context category: Address change")
    print(f"   Fragment resolved to: {result2.get('response_tag')}")
    print(f"   Should be address-change-related fee")
    print(f"   [OK] PASS" if result2.get('is_relevant') else "   [X] FAIL")

def test_consulate_not_affected():
    """
    Test 4: Ensure consulate classification still works
    Context detection should NOT interfere
    """
    print_section("TEST 4: Consulate Classification (Should Still Work)")
    
    messages = []
    
    print("Asking for consulate address")
    print("-" * 80)
    result = make_request(
        "আমেরিকায় বাংলাদেশ দূতাবাসের ঠিকানা কি?",
        messages
    )
    
    print("\nRESULT:")
    print(f"   Should be detected by consulate classifier")
    print(f"   Response tag: {result.get('response_tag')}")
    print(f"   Should contain address info")
    print(f"   [OK] PASS (consulate works)" if 'consulate' in result.get('response_tag', '').lower() else "   [WARN] Check consulate classifier")

def test_form_flow_not_affected():
    """
    Test 5: Form-based conversation still works
    """
    print_section("TEST 5: Form Flow (Should Still Work)")
    
    messages = []
    
    # Turn 1: Trigger foreign resident form
    print("TURN 1: Trigger foreign resident form")
    print("-" * 80)
    result1 = make_request(
        "প্রবাসী নিবন্ধন করতে চাই",
        messages
    )
    
    messages = json.loads(result1['messages'])
    
    time.sleep(1)
    
    # Turn 2: Provide country
    print("\n\nTURN 2: Provide country name")
    print("-" * 80)
    result2 = make_request(
        "যুক্তরাষ্ট্র",
        messages
    )
    
    print("\nRESULT:")
    print(f"   Form should detect country and provide consulate info")
    print(f"   Response tag: {result2.get('response_tag')}")
    print(f"   [OK] PASS (form flow works)" if 'foreign' in result2.get('response_tag', '').lower() else "   [WARN] Check form handler")

if __name__ == "__main__":
    print("\n" + "=" * 40)
    print("CONTEXT DETECTION (FRACTION HANDLING) TEST SUITE - PRODUCTION")
    print("Testing integration with consulate classifier and multi-turn forms")
    print("=" * 40)
    
    try:
        # Core fraction detection tests
        test_fraction_with_context()
        time.sleep(2)
        
        test_fraction_without_context()
        time.sleep(2)
        
        test_address_change_fee()
        time.sleep(2)
        
        # Ensure existing features still work
        test_consulate_not_affected()
        time.sleep(2)
        
        test_form_flow_not_affected()
        
        print_section("[OK] ALL TESTS COMPLETED")
        print("\nCheck server console for detailed context detection logs")
        print("   Look for: FRACTION TAG DETECTED")
        print("   Look for: CONTEXT AUGMENTATION PIPELINE")
        print("   Look for: SECOND STAGE SUCCESS")
        
    except requests.exceptions.ConnectionError:
        print("\n[ERROR] Cannot connect to API endpoint")
        print("   Please ensure server is running:")
        print("   cd election-commission-SIT-statehandling")
        print("   uvicorn e5.e5_main:app --reload")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()

