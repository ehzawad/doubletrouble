#!/bin/bash

# Ensure UTF-8
export LC_ALL=en_US.UTF-8
export LANG=en_US.UTF-8

BASE_URL="http://localhost:8002/ec_bot/"

echo "====================================================================="
echo "DUAL-SIGNAL SYSTEM TESTS"
echo "====================================================================="

# Check server first
echo ""
echo "Checking server connectivity..."
if ! curl -s --connect-timeout 3 "http://localhost:8002/" > /dev/null 2>&1; then
    echo "[ERROR] Server not responding at localhost:8002"
    echo "Start the server first: uvicorn main:app --host 0.0.0.0 --port 8002"
    exit 1
fi
echo "[OK] Server is running"

echo ""
echo "Test 1: Basic NID correction cost query (Dual-Signal)"
echo "--------------------------------------------------------------------"
curl -s -X POST "$BASE_URL" \
  -H "Content-Type: application/json; charset=utf-8" \
  -d '{"question": "এনআইডি কার্ড সংশোধন করতে কত টাকা লাগে", "messages": "[]", "chat_id": "test1"}' \
  | python3 -c "import sys,json; print(json.dumps(json.load(sys.stdin),ensure_ascii=False,indent=2))" 2>/dev/null || echo "[ERROR] Failed to parse response"

echo ""
echo "Test 2: Consulate address query (binary classifier)"
echo "--------------------------------------------------------------------"
curl -s -X POST "$BASE_URL" \
  -H "Content-Type: application/json; charset=utf-8" \
  -d '{"question": "সৌদি আরবে বাংলাদেশ দূতাবাসের ঠিকানা কি", "messages": "[]", "chat_id": "test2"}' \
  | python3 -c "import sys,json; print(json.dumps(json.load(sys.stdin),ensure_ascii=False,indent=2))" 2>/dev/null || echo "[ERROR] Failed to parse response"

echo ""
echo "Test 3: Foreign resident registration (multi-turn form)"
echo "--------------------------------------------------------------------"
curl -s -X POST "$BASE_URL" \
  -H "Content-Type: application/json; charset=utf-8" \
  -d '{"question": "আমি বিদেশে থাকি ভোটার হতে চাই", "messages": "[]", "chat_id": "test3"}' \
  | python3 -c "import sys,json; print(json.dumps(json.load(sys.stdin),ensure_ascii=False,indent=2))" 2>/dev/null || echo "[ERROR] Failed to parse response"

echo ""
echo "====================================================================="
echo "TESTS COMPLETE"
echo "====================================================================="
