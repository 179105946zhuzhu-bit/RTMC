from models.core import *
# ============================================================
# 15. CSV output and argument configuration
# ============================================================

def save_csv(path, rows):
    if not rows:
        return

    with path.open(
            "w",
            encoding="utf-8-sig",
            newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=(
            "History-conditioned QK "
            "and TIR for UEA clustering"
        )
    )

    ap.add_argument(
        "--data_dir",
        type=Path,
        default=Path(
            "./data"
        ),
    )

    ap.add_argument(
        "--results_dir",
        type=Path,
        default=Path(
            "results_history_tir"
        ),
    )

    ap.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT10,
    )

    ap.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANTS,
        default=[
            "proposed",
            "legacy",
            "legacy_matched",
        ],
    )

    ap.add_argument(
        "--split",
        choices=[
            "test",
            "train",
            "all",
        ],
        default="test",
    )

    ap.add_argument(
        "--check_only",
        action="store_true",
    )

    ap.add_argument(
        "--strict",
        action="store_true",
    )

    ap.add_argument(
        "--max_length",
        type=int,
        default=256,
    )

    ap.add_argument(
        "--no_normalize",
        action="store_true",
    )

    ap.add_argument(
        "--window",
        type=int,
        default=8,
    )

    ap.add_argument(
        "--baseline_window",
        type=int,
        default=15,
    )

    ap.add_argument(
        "--baseline_stride",
        type=int,
        default=5,
    )

    ap.add_argument(
        "--keep_ratio",
        type=float,
        default=0.5,
    )

    ap.add_argument(
        "--token_h",
        type=int,
        default=16,
    )

    ap.add_argument(
        "--qk",
        type=int,
        default=16,
    )

    ap.add_argument(
        "--token_dim",
        type=int,
        default=32,
    )

    ap.add_argument(
        "--state_channels",
        type=int,
        default=32,
    )

    ap.add_argument(
        "--state_dim",
        type=int,
        default=8,
    )

    ap.add_argument(
        "--rank",
        type=int,
        default=8,
    )

    ap.add_argument(
        "--hidden",
        type=int,
        default=64,
    )

    ap.add_argument(
        "--ste_temp",
        type=float,
        default=0.1,
    )

    ap.add_argument(
        "--tau_sel",
        type=float,
        default=0.2,
    )

    ap.add_argument(
        "--tau_contra",
        type=float,
        default=0.2,
    )

    ap.add_argument(
        "--lambda_intra",
        type=float,
        default=1.0,
    )

    ap.add_argument(
        "--lambda_inter",
        type=float,
        default=1.0,
    )

    ap.add_argument(
        "--gamma",
        type=float,
        default=1.0,
    )

    ap.add_argument(
        "--lambda_trans",
        type=float,
        default=1.0,
    )

    ap.add_argument(
        "--views",
        type=int,
        default=3,
    )

    ap.add_argument(
        "--epochs",
        type=int,
        default=100,
    )

    ap.add_argument(
        "--warmup",
        type=int,
        default=10,
    )

    ap.add_argument(
        "--cluster_every",
        type=int,
        default=5,
    )

    ap.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[
            2022,
            2023,
            2024,
            2025,
            2026,
        ],
    )

    ap.add_argument(
        "--batch_size",
        type=int,
        default=16,
    )

    ap.add_argument(
        "--lr",
        type=float,
        default=1e-3,
    )

    ap.add_argument(
        "--weight_decay",
        type=float,
        default=1e-5,
    )

    ap.add_argument(
        "--grad_clip",
        type=float,
        default=1.0,
    )

    ap.add_argument(
        "--log_every",
        type=int,
        default=10,
    )

    ap.add_argument(
        "--device",
        default=(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        ),
    )

    ap.add_argument(
        "--max_tokens",
        type=int,
        default=384,
    )

    return ap.parse_args(argv)


# ============================================================
# 16. Run all datasets and experiments
# ============================================================

def main(argv=None):
    args = parse_args(argv)

    if (
            not 0 < args.keep_ratio <= 1
            or args.window < 1
            or args.batch_size < 1
    ):
        raise ValueError(
            "Invalid masking or window settings."
        )

    if (
            args.views < 2
            or args.cluster_every < 1
            or args.tau_sel <= 0
    ):
        raise ValueError(
            "Invalid training configuration."
        )

    if (
            args.device.startswith("cuda")
            and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA is unavailable. Use --device cpu."
        )

    args.results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(args.device)

    print(
        "data_dir =",
        args.data_dir,
        "device =",
        device,
        flush=True,
    )

    rows = []
    detailed = []
    errors = []

    for name in args.datasets:

        try:

            x, y, source = load_local(
                args.data_dir,
                name,
                args.split,
                args.max_length,
                not args.no_normalize,
            )

            n, t, d = x.shape
            k = len(np.unique(y))

            if k <= 1 or k >= n:
                raise ValueError(
                    f"Invalid K={k}, N={n}"
                )

            print(
                f"\n[{name}] "
                f"N={n} T={t} D={d} K={k}; "
                f"files={source}",
                flush=True,
            )

            if (
                    args.window * d
                    > args.max_tokens
                    and any(
                z not in (
                        "legacy",
                        "legacy_matched",
                )
                for z in args.variants
            )
            ):
                raise ValueError(
                    f"w*D={args.window * d} "
                    f"exceeds {args.max_tokens}"
                )

            if args.check_only:
                continue

            for variant in args.variants:

                scores = []
                scores_kmeans = []

                for seed in args.seeds:

                    path = (
                            args.results_dir
                            / name
                            / variant
                            / f"seed_{seed}"
                    )

                    path.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    t0 = time.time()

                    print(
                        f"  variant={variant}, "
                        f"seed={seed}",
                        flush=True,
                    )

                    if variant.startswith("legacy"):

                        score = legacy_seed(
                            x,
                            y,
                            args,
                            seed,
                            device,
                            path,
                            matched=(
                                    variant
                                    == "legacy_matched"
                            ),
                        )

                        km_path = (
                                path / "kmeans_metrics.json"
                        )

                        scores_kmeans.append(
                            json.loads(
                                km_path.read_text(
                                    encoding="utf8"
                                )
                            )
                        )

                    else:

                        score = proposed_seed(
                            x,
                            y,
                            args,
                            variant,
                            seed,
                            device,
                            path,
                        )

                    scores.append(score)

                    elapsed = round(
                        time.time() - t0,
                        2,
                    )

                    detailed.append({
                        "dataset": name,
                        "method": variant,
                        "seed": seed,
                        "seconds": elapsed,
                        **score,
                    })

                    (
                            path / "metrics.json"
                    ).write_text(
                        json.dumps(
                            {
                                "dataset": name,
                                "variant": variant,
                                "seed": seed,
                                "metrics": score,
                                "seconds": elapsed,
                                "files": source,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

                    print(
                        "    "
                        + " ".join(
                            f"{m}={v:.4f}"
                            for m, v in score.items()
                        ),
                        flush=True,
                    )

                result_groups = [
                    (variant, scores)
                ]

                if scores_kmeans:
                    result_groups.append(
                        (
                            variant + "__kmeans",
                            scores_kmeans,
                        )
                    )

                for label, values in result_groups:

                    row = {
                        "dataset": name,
                        "method": label,
                        "N": n,
                        "T": t,
                        "D": d,
                        "K": k,
                        "split": args.split,
                        "seeds": len(values),
                        "window": (
                            args.baseline_window
                            if variant == "legacy"
                            else args.window
                        ),
                        "keep_ratio": args.keep_ratio,
                    }

                    for metric in (
                            "ACC",
                            "F1",
                            "NMI",
                            "ARI",
                    ):
                        z = np.array(
                            [
                                s[metric]
                                for s in values
                            ],
                            dtype=float,
                        )

                        row[
                            f"{metric}_mean"
                        ] = float(z.mean())

                        row[
                            f"{metric}_std"
                        ] = (
                            float(
                                z.std(ddof=1)
                            )
                            if len(z) > 1
                            else 0.0
                        )

                    rows.append(row)

                    print(
                        "  Summary",
                        name,
                        label,
                        " ".join(
                            f"{m}="
                            f"{row[m + '_mean']:.4f}"
                            f"±{row[m + '_std']:.4f}"
                            for m in (
                                "ACC",
                                "NMI",
                                "ARI",
                                "F1",
                            )
                        ),
                        flush=True,
                    )

                save_csv(
                    args.results_dir / "summary.csv",
                    rows,
                )

                save_csv(
                    args.results_dir / "per_seed.csv",
                    detailed,
                )

        except Exception as err:

            print(
                "  ERROR",
                name,
                repr(err),
                flush=True,
            )

            errors.append({
                "dataset": name,
                "error": repr(err),
            })

            if args.strict:
                raise

    if errors:
        (
                args.results_dir / "errors.json"
        ).write_text(
            json.dumps(
                errors,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    if args.check_only:

        print(
            "Dataset check finished.",
            flush=True,
        )

    else:

        print(
            "Experiment finished:",
            (
                    args.results_dir / "summary.csv"
            ).resolve(),
            flush=True,
        )


if __name__ == "__main__":
    main()

