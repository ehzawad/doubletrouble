#!/bin/bash
# Quick test script for consulate classifier
# Usage: ./quick_test_consulate.sh

BASE_URL="http://localhost:8002/ec_bot/"

echo "════════════════════════════════════════════════════════════════════════════════"
echo "                    QUICK TEST: Consulate Classifier"
echo "════════════════════════════════════════════════════════════════════════════════"
echo ""

# Check if server is running first
echo "Checking server connectivity..."
if ! curl -s --connect-timeout 3 "http://localhost:8002/" > /dev/null 2>&1; then
    echo "[ERROR] Server not responding at localhost:8002"
    echo "Start the server first: uvicorn main:app --host 0.0.0.0 --port 8002"
    exit 1
fi
echo "[OK] Server is running"
echo ""

# Test 1: Qatar address query
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "TEST 1: Direct Qatar Address Query"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Query: আমি কাতার থাকি। ভোটার নিবন্ধনের জন্য ঠিকানা প্রয়োজন"
echo "Expected: Qatar consulate address (direct, bypass RAG)"
echo ""
curl -s -X POST "$BASE_URL" \
  -H "Content-Type: application/json; charset=utf-8" \
  -d '{"question":"আমি কাতার থাকি। ভোটার নিবন্ধনের জন্য ঠিকানা প্রয়োজন","messages":"[]","chat_id":"test_1"}' \
  | python3 -c "
import sys, json
try:
r = json.load(sys.stdin)
    print(f'[+] Response Tag: {r.get(\"response_tag\", \"N/A\")}')
    print(f'[+] Probability: {r.get(\"probability\", 0):.3f}')
    resp = r.get('response', '')
    print(f'[+] Response: {resp[:150]}...' if len(resp) > 150 else f'[+] Response: {resp}')
except Exception as e:
    print(f'[ERROR] {e}')
"
echo ""
echo ""

# Test 2: Saudi Arabia embassy
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "TEST 2: Saudi Arabia Embassy Address"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Query: সৌদি আরবে দূতাবাসের ঠিকানা কী?"
echo "Expected: Saudi Arabia consulate addresses (direct)"
echo ""
curl -s -X POST "$BASE_URL" \
  -H "Content-Type: application/json; charset=utf-8" \
  -d '{"question":"সৌদি আরবে দূতাবাসের ঠিকানা কী?","messages":"[]","chat_id":"test_2"}' \
  | python3 -c "
import sys, json
try:
r = json.load(sys.stdin)
    print(f'[+] Response Tag: {r.get(\"response_tag\", \"N/A\")}')
    print(f'[+] Probability: {r.get(\"probability\", 0):.3f}')
    resp = r.get('response', '')
    print(f'[+] Response: {resp[:150]}...' if len(resp) > 150 else f'[+] Response: {resp}')
except Exception as e:
    print(f'[ERROR] {e}')
"
echo ""
echo ""

# Test 3: Process question (NOT address)
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "TEST 3: Process Question (NOT Address)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Query: প্রবাসে নিবন্ধন করতে কি কি লাগবে?"
echo "Expected: Should go to RAG (foreign_resident_card_registration_required_documents)"
echo ""
curl -s -X POST "$BASE_URL" \
  -H "Content-Type: application/json; charset=utf-8" \
  -d '{"question":"প্রবাসে নিবন্ধন করতে কি কি লাগবে?","messages":"[]","chat_id":"test_3"}' \
  | python3 -c "
import sys, json
try:
r = json.load(sys.stdin)
    print(f'[+] Response Tag: {r.get(\"response_tag\", \"N/A\")}')
    print(f'[+] Probability: {r.get(\"probability\", 0):.3f}')
    resp = r.get('response', '')
    print(f'[+] Response: {resp[:150]}...' if len(resp) > 150 else f'[+] Response: {resp}')
except Exception as e:
    print(f'[ERROR] {e}')
"
echo ""
echo ""

# Test 4: Unapproved country (USA)
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "TEST 4: Unapproved Country (USA)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Query: আমি আমেরিকায় আছি, কনস্যুলেট কোথায়?"
echo "Expected: 'No consulate available' message"
echo ""
curl -s -X POST "$BASE_URL" \
  -H "Content-Type: application/json; charset=utf-8" \
  -d '{"question":"আমি আমেরিকায় আছি, কনস্যুলেট কোথায়?","messages":"[]","chat_id":"test_4"}' \
  | python3 -c "
import sys, json
try:
r = json.load(sys.stdin)
    print(f'[+] Response Tag: {r.get(\"response_tag\", \"N/A\")}')
    print(f'[+] Probability: {r.get(\"probability\", 0):.3f}')
    print(f'[+] Response: {r.get(\"response\", \"\")}')
except Exception as e:
    print(f'[ERROR] {e}')
"
echo ""
echo ""

# Test 5: Edge case - Qatar but NOT asking for address
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "TEST 5: Edge Case - Qatar + Lost NID (NOT Address Query)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Query: আমি কাতার থাকি। আমার এনআইডি হারিয়ে গেছে"
echo "Expected: Should NOT return consulate address (classifier should reject)"
echo ""
curl -s -X POST "$BASE_URL" \
  -H "Content-Type: application/json; charset=utf-8" \
  -d '{"question":"আমি কাতার থাকি। আমার এনআইডি হারিয়ে গেছে","messages":"[]","chat_id":"test_5"}' \
  | python3 -c "
import sys, json
try:
r = json.load(sys.stdin)
    print(f'[+] Response Tag: {r.get(\"response_tag\", \"N/A\")}')
    print(f'[+] Probability: {r.get(\"probability\", 0):.3f}')
    resp = r.get('response', '')
    print(f'[+] Response: {resp[:150]}...' if len(resp) > 150 else f'[+] Response: {resp}')
except Exception as e:
    print(f'[ERROR] {e}')
"
echo ""
echo ""

echo "════════════════════════════════════════════════════════════════════════════════"
echo "                              TESTS COMPLETE"
echo "════════════════════════════════════════════════════════════════════════════════"
echo ""
echo "SUCCESS CRITERIA:"
echo "  [+] Test 1-2: Should show 'foreign_resident_consulate_info' tag"
echo "  [+] Test 3: Should show 'foreign_resident_card_registration_required_documents'"
echo "  [+] Test 4: Should show 'foreign_resident_no_consulate' tag"
echo "  [+] Test 5: Should NOT show 'foreign_resident_consulate_info' tag"
echo ""
