"""Chat with the bot in the terminal:  python chat.py

Shows the standalone rewrite, route, filters and sources for every reply. Type 'new' to reset.
"""
from src.pipeline import create_pipeline


def main():
    pipeline = create_pipeline()
    history = []
    while True:
        q = input("Your question ('exit' to quit, 'new' to reset): ")
        if q.lower() == "exit":
            break
        if q.lower() == "new":
            history = []
            print("   (conversation reset)\n")
            continue
        r = pipeline.ask(q, history)
        history.append((q, r["text"]))
        print(f"A: {r['text']}\n   route={r['route']} found={r['found']} lang={r['language']}")
        if r["standalone"] != q:
            print(f"   standalone={r['standalone']}")
        if r["filters"]:
            print(f"   filters={ {k: v for k, v in r['filters'].items() if v is not None} }")
        print(f"   sources={r['sources']}\n")


if __name__ == "__main__":
    main()
