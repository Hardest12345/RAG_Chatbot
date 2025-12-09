import requests
import json

def test_rag_endpoint():
    base_url = "http://localhost:5001"
    
    # Test 1: Dengan generation
    print("Test 1: Dengan AI Generation")
    response1 = requests.post(f"{base_url}/rag", json={
        "question": "cara membuat KTP baru",
        "use_generation": True,
        "max_chunks": 3
    })
    
    print(f"Status: {response1.status_code}")
    print(f"Response: {json.dumps(response1.json(), indent=2, ensure_ascii=False)}")
    print("-" * 80)
    
    # Test 2: Tanpa generation (structured only)
    print("\nTest 2: Tanpa AI Generation (Structured only)")
    response2 = requests.post(f"{base_url}/rag", json={
        "question": "syarat membuat Kartu Keluarga",
        "use_generation": False,
        "max_chunks": 5
    })
    
    print(f"Status: {response2.status_code}")
    print(f"Response: {json.dumps(response2.json(), indent=2, ensure_ascii=False)}")
    print("-" * 80)
    
    # Test 3: Endpoint biasa untuk perbandingan
    print("\nTest 3: Endpoint biasa (/ask)")
    response3 = requests.post(f"{base_url}/ask", data={
        "question": "cara membuat KTP"
    })
    
    print(f"Status: {response3.status_code}")
    data3 = response3.json()
    print(f"Answer type: {data3.get('answer_type', 'N/A')}")
    print(f"Confidence: {data3.get('confidence', 'N/A')}")
    print(f"Answer preview: {data3.get('answer', '')[:200]}...")
    print("-" * 80)

if __name__ == "__main__":
    test_rag_endpoint()