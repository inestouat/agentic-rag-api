import argparse
import requests
import json
import sys
import time

SERVER_URL = "http://localhost:8000"

def stream_output(text, delay=0.02):
    for char in text:
        sys.stdout.write(char)
        sys.stdout.flush()
        time.sleep(delay)
    print()

def main():
    parser = argparse.ArgumentParser(description="Query the Agentic RAG API")
    parser.add_argument("--query", "-q", type=str, required=True, help="Your question")
    parser.add_argument("--raw", "-r", action="store_true", help="Show raw JSON response")
    
    args = parser.parse_args()
    
    print(f"Query: {args.query}")
    print("Researching and writing...\n")
    
    try:
        response = requests.post(
            f"{SERVER_URL}/predict",
            json={"query": args.query},
            timeout=120
        )
        response.raise_for_status()
        
        data = response.json()
        
        if args.raw:
            print(json.dumps(data, indent=2))
            return
            
        output = data.get("output", {})
        
        if output.get("status") == "error":
            print(f"Error: {output.get('message')}")
            return
            
        result = output.get("result", "No result")
        print("Answer:")
        stream_output(result)
        
    except requests.exceptions.Timeout:
        print("Request timed out.")
    except requests.exceptions.ConnectionError:
        print(f"Cannot connect to server at {SERVER_URL}")
        print("Is the server running? (python server.py)")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
