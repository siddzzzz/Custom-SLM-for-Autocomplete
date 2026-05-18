import requests
try:
    print("Testing google.com...")
    r = requests.get("https://www.google.com", timeout=5)
    print(f"Google status: {r.status_code}")
    
    print("Testing wikipedia random...")
    r = requests.get("https://en.wikipedia.org/wiki/Special:Random", timeout=5)
    print(f"Wiki status: {r.status_code}")
    print(f"Wiki URL: {r.url}")
except Exception as e:
    print(f"Error: {e}")
