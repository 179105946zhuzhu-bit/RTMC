import sys
from .runner import main as run

def main():
    run(["--variants", *['proposed', 'no_history', 'no_tir', 'local_topk', 'no_inter', 'relsoftmax'], "--results_dir", "results/ablation", *sys.argv[1:]])

if __name__ == "__main__":
    main()
