#!/usr/bin/env python3
"""
Test Yes/No Handler - Follow-up Question Detection

Tests:
1. Normal question -> YES -> "What help needed?"
2. YES -> YES -> YES (3x spam) -> End conversation
3. Normal question -> NO -> End conversation
4. After YES, ask actual question -> RAG answer
"""

import requests
import json
import sys

BASE_URL = "http://localhost:8002/ec_bot/"

def print_test_header(test_num, description):
    """Print formatted test header"""
    print(f"\n{'='*80}")
    print(f"TEST {test_num}: {description}")
    print(f"{'='*80}")

def print_response(response_data, indent=""):
    """Print formatted response"""
    print(f"{indent}Tag: {response_data.get('response_tag')}")
    print(f"{indent}Response: {response_data.get('response', '')[:150]}...")
    print(f"{indent}Finished: {response_data.get('is_conversation_finished')}")
    print(f"{indent}Source: {response_data.get('prediction_source')}")

def make_request(question, messages="[]"):
    """Make API request"""
    response = requests.post(
        BASE_URL,
        params={"_skip_fraction_handling": "false"},
        json={"question": question, "messages": messages, "chat_id": "test_yesno"}
    )
    return response.json()

def test_1_normal_then_yes():
    """Test 1: Ask question -> get answer with follow-up -> say YES"""
    print_test_header(1, "Normal question -> Answer with follow-up -> YES -> Ask what help")
    
    # Step 1: Ask a normal question
    q1 = "এনআইডি কার্ড সংশোধন করতে কত টাকা লাগে?"
    print(f"\nStep 1 - Question: {q1}")
    r1 = make_request(q1)
    messages1 = r1['messages']
    print_response(r1, "  ")
    
    # Check response has follow-up
    assert "আপনার সমস্যাটি সমাধানে" in r1['response'], "Response should have follow-up question"
    print("  [OK] Response has follow-up question")
    
    # Step 2: Say YES
    q2 = "হ্যাঁ"
    print(f"\nStep 2 - Say YES: {q2}")
    r2 = make_request(q2, messages1)
    messages2 = r2['messages']
    print_response(r2, "  ")
    
    assert r2['response_tag'] == 'need_more_help', f"Should be need_more_help, got {r2['response_tag']}"
    assert "কি তথ্য দিয়ে সাহায্য করতে পারি" in r2['response'], "Should ask what help needed"
    assert r2['is_conversation_finished'] == False, "Conversation should NOT be finished"
    
    print("\n[OK] PASS: YES handled correctly, asked for topic")
    return messages2

def test_2_spam_detection():
    """Test 2: Say YES 3 times -> SPAM detected -> End conversation"""
    print_test_header(2, "YES -> YES -> YES (spam) -> End conversation")
    
    # Step 1: Normal question
    q1 = "ভোটার আইডি হারিয়ে গেলে কি করব?"
    print(f"\nStep 1 - Question: {q1}")
    r1 = make_request(q1)
    messages = r1['messages']
    
    # Step 2-4: Say YES 3 times
    for i in range(3):
        q = "হ্যাঁ"
        print(f"\nStep {i+2} - Say YES: {q}")
        r = make_request(q, messages)
        messages = r['messages']
        print_response(r, "  ")
        
        if i < 2:  # First 2 YES
            assert r['response_tag'] == 'need_more_help', f"YES {i+1} should be need_more_help"
        else:  # 3rd YES - spam
            assert r['response_tag'] == 'goodbye', f"YES 3 (spam) should be goodbye, got {r['response_tag']}"
            assert r['is_conversation_finished'] == True, "Spam should end conversation"
            assert "ধন্যবাদ" in r['response'], "Should thank and end"
    
    print("\n[OK] PASS: Spam detected after 3 YES, conversation ended")

def test_3_normal_then_no():
    """Test 3: Ask question -> get answer -> say NO -> End conversation"""
    print_test_header(3, "Normal question -> Answer with follow-up -> NO -> End conversation")
    
    # Step 1: Ask a normal question
    q1 = "এনআইডি কার্ড কিভাবে পাবো?"
    print(f"\nStep 1 - Question: {q1}")
    r1 = make_request(q1)
    messages1 = r1['messages']
    print_response(r1, "  ")
    
    # Step 2: Say NO
    q2 = "না"
    print(f"\nStep 2 - Say NO: {q2}")
    r2 = make_request(q2, messages1)
    print_response(r2, "  ")
    
    assert r2['response_tag'] == 'goodbye', f"Should be goodbye, got {r2['response_tag']}"
    assert "ধন্যবাদ" in r2['response'], "Should thank user"
    assert r2['is_conversation_finished'] == True, "Conversation should be finished"
    
    print("\n[OK] PASS: NO handled correctly, conversation ended with thanks")

def test_4_yes_then_question():
    """Test 4: YES -> Then ask actual question -> RAG answer"""
    print_test_header(4, "YES -> Then ask actual question -> RAG answer (not spam)")
    
    # Step 1: Normal question
    q1 = "এনআইডি সংশোধন করতে কি কি কাগজপত্র লাগে?"
    print(f"\nStep 1 - Question: {q1}")
    r1 = make_request(q1)
    messages1 = r1['messages']
    
    # Step 2: Say YES
    q2 = "জি"
    print(f"\nStep 2 - Say YES: {q2}")
    r2 = make_request(q2, messages1)
    messages2 = r2['messages']
    print_response(r2, "  ")
    
    assert r2['response_tag'] == 'need_more_help'
    
    # Step 3: Ask actual question (NOT yes/no)
    q3 = "কার্ড পেতে কত দিন লাগে?"
    print(f"\nStep 3 - Actual question: {q3}")
    r3 = make_request(q3, messages2)
    print_response(r3, "  ")
    
    # Should go to RAG, not yes/no handler
    assert r3['response_tag'] != 'need_more_help', "Should NOT be need_more_help"
    assert r3['response_tag'] != 'goodbye', "Should NOT be goodbye"
    assert r3['prediction_source'] != 'yesno_handler', "Should NOT be yesno_handler"
    
    print("\n[OK] PASS: After YES, actual question goes to RAG")

def test_5_english_yes_no():
    """Test 5: Test English variants (yes/no)"""
    print_test_header(5, "English variants - yes/no handling")
    
    # Step 1: Normal question
    q1 = "ভোটার হতে কি বয়স লাগে?"
    print(f"\nStep 1 - Question: {q1}")
    r1 = make_request(q1)
    messages1 = r1['messages']
    
    # Step 2: Say "ji" (Bengali transliterated)
    q2 = "জি"
    print(f"\nStep 2 - Say 'জি': {q2}")
    r2 = make_request(q2, messages1)
    print_response(r2, "  ")
    
    assert r2['response_tag'] == 'need_more_help', f"'জি' should be detected as YES"
    
    print("\n[OK] PASS: Bengali variants detected correctly")

def run_all_tests():
    """Run all test scenarios"""
    print("\n" + "="*80)
    print("YES/NO HANDLER TEST SUITE")
    print("="*80)
    print("Testing follow-up question handling with spam protection")
    print("="*80)

    tests = [
        test_1_normal_then_yes,
        test_2_spam_detection,
        test_3_normal_then_no,
        test_4_yes_then_question,
        test_5_english_yes_no,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"\n[X] FAIL: {e}")
            failed += 1
            import traceback
            traceback.print_exc()

    print("\n" + "="*80)
    print(f"TEST SUMMARY: {passed} passed, {failed} failed")
    print("="*80)

    return failed == 0

if __name__ == "__main__":
    # Check if server is running
    try:
        requests.get("http://localhost:8002/")
    except requests.exceptions.ConnectionError:
        print("ERROR: Server is not running. Start the server with:")
        print("  uvicorn main:app --host 0.0.0.0 --port 8002")
        sys.exit(1)

    success = run_all_tests()
    sys.exit(0 if success else 1)
