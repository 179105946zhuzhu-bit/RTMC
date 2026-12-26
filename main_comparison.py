import sys
from .runner import main as run

def main():
    run(["--variants", *['proposed', 'legacy', 'legacy_matched'], "--results_dir", "results/comparison", *sys.argv[1:]])

if __name__ == "__main__":
    main()
