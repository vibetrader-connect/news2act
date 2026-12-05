import sys

def main() -> int:
    try:
        print("Doing work...")
        raise ValueError("An example error")  # Simulate an error for demonstration
        return 0  # Signals success to the OS
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1  # Signals failure to the OS

if __name__ == "__main__":
    sys.exit(main())
    #main()