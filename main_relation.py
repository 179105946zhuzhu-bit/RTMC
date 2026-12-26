import sys
from .runner import main as run

def main():
    run(["--variants", *['proposed', 'relsoftmax'], "--results_dir", "results/relation", *sys.argv[1:]])

if __name__ == "__main__":
    main()
