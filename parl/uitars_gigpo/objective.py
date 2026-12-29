"""Global token weights for the UI-TARS and GUI-Owl training objectives."""

GROUP_WEIGHTS = {"normal": 0.90, "anchor": 0.09, "recovery": 0.01}
NORMAL_KL_COEF = 0.01


def add_kl_argument(parser):
    parser.add_argument("--nokl", action="store_true",
                        help="Disable ordinary-step Base KL and skip all zero-advantage steps, keeping grouped PPO")


def set_loss_denominators(rows, *, use_kl_loss=True):
    """Compute both denominators on the full batch, before filtering or splitting GPUs."""
    by_type = {}
    for row in rows:
        counts = by_type.setdefault(row["perturbation_type"], dict.fromkeys(GROUP_WEIGHTS, 0))
        n = sum(row["loss_mask"])
        if n <= 0:
            raise ValueError("Step has no valid output tokens")
        counts[row["loss_group"]] += n

    # Each perturbation contributes 1/K. Within a type, redistribute absent groups'
    # weight proportionally among the groups with tokens, even if their advantage is zero.
    normal_tokens = sum(counts["normal"] for counts in by_type.values()) if use_kl_loss else 0
    denominators = {}
    for kind, counts in by_type.items():
        present = sum(GROUP_WEIGHTS[g] for g, n in counts.items() if n)
        for group, n in counts.items():
            if n:
                denominators[kind, group] = len(by_type) * n * (present / GROUP_WEIGHTS[group])
    for row in rows:
        group = row["loss_group"]
        row["loss_denominator"] = denominators[row["perturbation_type"], group]
        # Independent ordinary-token KL mean. Never multiply this by the PPO weight.
        row["kl_denominator"] = normal_tokens if group == "normal" else 0
    return {kind: sum(counts.values()) for kind, counts in by_type.items()}
