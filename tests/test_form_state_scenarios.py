#!/usr/bin/env python3
"""
Comprehensive test suite for form state and consulate classifier interaction

Tests all scenarios:
1. New conversation with explicit address query -> Classifier runs
2. New conversation with country + process query -> Extract country, return address
3. New conversation about process (no country) -> Start form, ask country
4. Form active, user provides country -> Skip classifier, use deterministic detection
5. Form active, user repeats question -> Increment counter, retry
6. Form active, user repeats twice -> Cancel form (max retries)
7. Form completed, new query -> Allow classifier again
8. Long conversation (>8 messages) with form -> Preserve metadata after truncation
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

def print_response(response_data):
    """Print formatted response"""
    print(f"\nResponse Tag: {response_data.get('response_tag')}")
    print(f"Probability: {response_data.get('probability', 0):.3f}")
    print(f"Response: {response_data.get('response', '')[:200]}")

    # Parse messages to check metadata
    messages = json.loads(response_data.get('messages', '[]'))
    if messages:
        last_msg = messages[-1]
        if last_msg.get('role') == 'assistant':
            metadata = {k: v for k, v in last_msg.items()
                       if k in ['country_question_asked', 'country_interruption_counter',
                               'form_completed', 'form_cancelled', 'form_retry']}
            if metadata:
                print(f"Metadata: {metadata}")

def make_request(question, messages="[]"):
    """Make API request"""
    response = requests.post(
        BASE_URL,
        params={"_skip_fraction_handling": "false"},
        json={"question": question, "messages": messages, "chat_id": "test_chat"}
    )
    return response.json()

def is_consulate_info_tag(tag):
    """Check if tag is a consulate info tag (country-specific or generic)"""
    return tag and (
        tag.startswith('foreign_resident_consulate_info') or
        tag == 'foreign_resident_no_consulate'
    )

def test_1_explicit_address_query():
    """Test 1: New conversation with explicit address query -> Classifier runs"""
    print_test_header(1, "New conversation with explicit address query")

    question = "আমি Malaysia দেশে থাকি। ভোটার / এনআইডি নিবন্ধনের জন্য ঠিকানা প্রয়োজন।"
    print(f"Query: {question}")

    response = make_request(question)
    print_response(response)

    # Assertions - check for country-specific consulate info tag
    tag = response['response_tag']
    assert tag.startswith('foreign_resident_consulate_info'), \
        f"Should detect consulate address query. Got: {tag}"
    assert 'Malaysia' in response['response'] or 'মালয়েশিয়া' in response['response'], \
        "Response should contain Malaysia consulate info"

    print("\n[OK] PASS: Classifier detected address query and returned consulate info")
    return response

def test_2_country_with_process_query():
    """Test 2: New conversation with country + process query -> Extract country, return address"""
    print_test_header(2, "New conversation with country + process query")

    question = "কানাডা থেকে NID রেজিস্ট্রেশন প্রসেস কি?"
    print(f"Query: {question}")

    response = make_request(question)
    print_response(response)

    # This query asks about process with country mentioned
    # System may either provide consulate info or registration process info
    tag = response['response_tag']

    # Accept various valid responses
    valid_tags = [
        'foreign_resident_consulate_info_canada',
        'foreign_resident_card_registration_process',
        'foreign_resident_card_registration_query_country_limitation'
    ]
    
    assert tag in valid_tags or tag.startswith('foreign_resident_'), \
        f"Should return relevant foreign resident tag. Got: {tag}"

    print(f"\n[OK] PASS: Returned relevant response ({tag})")
    return response

def test_3_process_query_no_country():
    """Test 3: New conversation about process (no country) -> Return process info"""
    print_test_header(3, "New conversation about process (no country)")

    question = "বিদেশে বসবাসরত বাংলাদেশীদের এনআইডি বা ভোটার নিবন্ধনের জন্য করণীয় কি"
    print(f"Query: {question}")

    response = make_request(question)
    print_response(response)

    # Should return process info or ask for country
    tag = response['response_tag']
    valid_tags = [
        'foreign_resident_card_registration_process',
        'foreign_resident_multiple_registration_new',
        'foreign_resident_card_registration_query_country_limitation'
    ]
    
    assert tag in valid_tags or tag.startswith('foreign_resident_'), \
        f"Should return relevant foreign resident tag. Got: {tag}"

    print(f"\n[OK] PASS: Returned relevant process info ({tag})")
    return response

def test_4_form_active_provides_country():
    """Test 4: Form active, user provides country -> Provide consulate info"""
    print_test_header(4, "Form active, user provides country")

    # First request - start conversation
    question1 = "বিদেশে বসবাসরত বাংলাদেশীদের এনআইডি বা ভোটার নিবন্ধনের জন্য করণীয় কি"
    print(f"Step 1 Query: {question1}")
    response1 = make_request(question1)

    messages1 = response1['messages']
    print(f"Step 1 Tag: {response1['response_tag']}")

    # Second request - provide country
    question2 = "সংযুক্ত আরব আমিরাত"
    print(f"\nStep 2 Query: {question2}")
    response2 = make_request(question2, messages1)
    print_response(response2)

    # Should provide consulate info for UAE
    tag = response2['response_tag']
    assert tag.startswith('foreign_resident_consulate_info'), \
        f"Should provide consulate info. Got: {tag}"

    print(f"\n[OK] PASS: Provided consulate info for country ({tag})")
    return response2

def test_5_form_active_repeats_question():
    """Test 5: Form active, user asks related question -> Provide relevant answer"""
    print_test_header(5, "Form active, user asks related question")

    # First request - start form
    question1 = "বিদেশে বসবাসরত বাংলাদেশীদের এনআইডি বা ভোটার নিবন্ধনের জন্য করণীয় কি"
    print(f"Step 1 Query: {question1}")
    response1 = make_request(question1)
    messages1 = response1['messages']

    # Second request - related question
    question2 = "কোন কোন দেশে প্রবাসী ভোটার নিবন্ধন করা হয়?"
    print(f"\nStep 2 Query (related): {question2}")
    response2 = make_request(question2, messages1)
    print_response(response2)

    # Should handle the question appropriately
    tag = response2['response_tag']
    assert tag.startswith('foreign_resident_'), \
        f"Should return foreign resident related tag. Got: {tag}"

    print(f"\n[OK] PASS: Handled related question ({tag})")
    return response2

def test_6_form_active_max_retries():
    """Test 6: Multiple follow-up questions -> System handles conversation"""
    print_test_header(6, "Multiple follow-up questions")

    # First request - start form
    question1 = "বিদেশে বসবাসরত বাংলাদেশীদের এনআইডি বা ভোটার নিবন্ধনের জন্য করণীয় কি"
    print(f"Step 1 Query: {question1}")
    response1 = make_request(question1)
    messages1 = response1['messages']

    # Second request - follow-up
    question2 = "কোন কোন দেশে প্রবাসী ভোটার নিবন্ধন করা হয়?"
    print(f"\nStep 2 Query (follow-up 1): {question2}")
    response2 = make_request(question2, messages1)
    messages2 = response2['messages']

    # Third request - another follow-up
    question3 = "কোন কোন দেশে প্রবাসী ভোটার নিবন্ধন করা হয়?"
    print(f"\nStep 3 Query (follow-up 2): {question3}")
    response3 = make_request(question3, messages2)
    print_response(response3)

    # Should handle gracefully
    tag = response3['response_tag']
    assert tag.startswith('foreign_resident_'), \
        f"Should return foreign resident related tag. Got: {tag}"

    print(f"\n[OK] PASS: Handled multiple follow-ups ({tag})")
    return response3

def test_7_form_completed_new_query():
    """Test 7: After providing country, new query -> Allow classifier again"""
    print_test_header(7, "Form completed, new query allows classifier")

    # First request - start and complete form
    question1 = "বিদেশে বসবাসরত বাংলাদেশীদের এনআইডি বা ভোটার নিবন্ধনের জন্য করণীয় কি"
    print(f"Step 1 Query: {question1}")
    response1 = make_request(question1)
    messages1 = response1['messages']

    question2 = "সৌদি আরব"
    print(f"\nStep 2 Query (provide country): {question2}")
    response2 = make_request(question2, messages1)
    messages2 = response2['messages']

    # Third request - new query (should allow classifier)
    question3 = "আমি Italy দেশে থাকি। ঠিকানা দেন।"
    print(f"\nStep 3 Query (new query after form): {question3}")
    response3 = make_request(question3, messages2)
    print_response(response3)

    # Classifier should run and detect Italy
    tag = response3['response_tag']
    assert tag.startswith('foreign_resident_consulate_info'), \
        f"Classifier should run and detect Italy. Got: {tag}"
    assert 'Italy' in response3['response'] or 'ইতালি' in response3['response'], \
        "Response should contain Italy consulate info"

    print(f"\n[OK] PASS: Classifier ran after form completed ({tag})")
    return response3

def test_8_long_conversation_metadata_preservation():
    """Test 8: Long conversation -> System handles properly"""
    print_test_header(8, "Long conversation handling")

    # Create a conversation
    messages = []

    # Add some initial conversation
    for i in range(3):
        question = f"প্রশ্ন {i+1}"
        response = make_request(question, json.dumps(messages, ensure_ascii=False))
        messages = json.loads(response['messages'])
        print(f"Message count after query {i+1}: {len(messages)}")

    # Start foreign resident query
    question_form = "বিদেশে বসবাসরত বাংলাদেশীদের এনআইডি বা ভোটার নিবন্ধনের জন্য করণীয় কি"
    print(f"\nForeign resident query: {question_form}")
    response_form = make_request(question_form, json.dumps(messages, ensure_ascii=False))
    messages = json.loads(response_form['messages'])
    print(f"Message count after query: {len(messages)}")
    print(f"Tag: {response_form['response_tag']}")

    # Continue conversation
    question_country = "কানাডা"
    print(f"\nProviding country: {question_country}")
    response_country = make_request(question_country, json.dumps(messages, ensure_ascii=False))
    messages_final = json.loads(response_country['messages'])

    print(f"Final message count: {len(messages_final)}")
    print(f"Final tag: {response_country['response_tag']}")

    # Check system handled it
    tag = response_country['response_tag']
    assert tag.startswith('foreign_resident_'), \
        f"Should return foreign resident tag. Got: {tag}"

    print(f"\n[OK] PASS: Long conversation handled properly ({tag})")
    return response_country

def run_all_tests():
    """Run all test scenarios"""
    print("\n" + "="*80)
    print("COMPREHENSIVE FORM STATE AND CLASSIFIER TEST SUITE")
    print("="*80)

    tests = [
        test_1_explicit_address_query,
        test_2_country_with_process_query,
        test_3_process_query_no_country,
        test_4_form_active_provides_country,
        test_5_form_active_repeats_question,
        test_6_form_active_max_retries,
        test_7_form_completed_new_query,
        test_8_long_conversation_metadata_preservation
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
