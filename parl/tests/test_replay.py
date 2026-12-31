"""Use veRL's clipped loss and optimizer step with a tiny CPU policy."""

from contextlib import contextmanager
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from uitars_gigpo.train import select_for_replay, set_loss_denominators


def row(advantages, mask):
    size = len(mask)
    return dict(prompt_ids=[1], response_ids=list(range(size)), images=[], loss_group="anchor",
                old_log_probs=[-2.1, -2.5, -2., -1.6, -2.2][:size],
                loss_mask=mask, advantages=advantages)


def tiny_update(rank, shards, n, work):
    import torch
    from uitars_gigpo.actor import _update_policy

    class TinyPolicy(torch.nn.Module):
        config = SimpleNamespace(image_token_id=7)

        def __init__(self):
            super().__init__()
            self.weights = torch.nn.Parameter(torch.arange(8, dtype=torch.float32) * rank)
            self.reference = False
            self.reference_calls = 0

        @contextmanager
        def disable_adapter(self):
            assert not self.training and not torch.is_grad_enabled()
            self.reference = True
            self.reference_calls += 1
            try:
                yield
            finally:
                self.reference = False

        def forward(self, *, logits_to_keep, **kwargs):
            if self.reference:
                logits = torch.arange(8, dtype=torch.float32) / 4
                return SimpleNamespace(logits=logits.expand(1, logits_to_keep, -1))
            assert self.training and torch.is_grad_enabled()
            return SimpleNamespace(logits=self.weights.expand(1, logits_to_keep, -1))

    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0),
                                image_processor=SimpleNamespace(merge_size=2))
    model = TinyPolicy()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.)
    metrics = _update_policy(shards[rank], n, processor, model, optimizer,
                             rank=rank, world_size=len(shards), rendezvous=work / "rdzv")
    assert model.reference_calls == sum(bool(s.get("kl_denominator")) for s in shards[rank])
    values = model.weights.detach()
    (work / f"{rank}.json").write_text(json.dumps([metrics, values.tolist()]))
    return metrics, values


class ReplayTest(unittest.TestCase):
    def test_streamed_replay_matches_serial_gradient_and_handles_long_rows(self):
        import torch
        from uitars_gigpo.actor import ScreenshotActor, replay_batches

        steps = [row([v] * n, [1] * n) for v, n in [(1., 2), (-2., 1), (.3, 7), (4., 3),
                                                    (.2, 1), (-.4, 2)]]
        waves = list(replay_batches(steps, 2, 6))
        self.assertEqual([len(w) for w in waves], [2, 1, 2, 1])
        self.assertEqual([s for w in waves for s in w], steps)
        if not torch.cuda.is_available():
            self.skipTest("requires a CUDA device to verify stream ordering")

        def run(size):
            model = torch.nn.Linear(128, 64, bias=False, device="cuda")
            with torch.no_grad():
                model.weight.fill_(.005)
            opt = torch.optim.SGD(model.parameters(), lr=.1)
            seen = set()

            def loss(step, denominator):
                seen.add(torch.cuda.current_stream().cuda_stream)
                x = torch.full((len(step["response_ids"]), 128), step["advantages"][0], device="cuda")
                return model(x).square().sum() / denominator

            def update():
                norm = model.weight.grad.norm()
                opt.step()
                return norm

            actor = SimpleNamespace(actor_module=model, actor_optimizer=opt, device=model.weight.device,
                                    replayed=0, _step_loss=loss, _optimizer_step=update)
            with patch.dict("os.environ", MG_REPLAY_STREAMS=str(size), MG_REPLAY_PAIR_TOKENS="6"):
                norm = ScreenshotActor.update_screenshots(actor, steps, 16)
            self.assertEqual(len(seen), size)
            self.assertEqual(actor.replayed, len(steps))
            return norm, model.weight.detach().cpu()

        torch.testing.assert_close(run(1), run(2), atol=0, rtol=0)

    def test_nokl_skips_zero_normal_rows_without_changing_group_means(self):
        import torch

        rows = [dict(row([0., 0., 100.], [1, 1, 0]), loss_group="normal", perturbation_type="A"),
                dict(row([.1], [1]), loss_group="normal", perturbation_type="A"),
                dict(row([.3], [1]), perturbation_type="A"),
                dict(row([.6], [1]), loss_group="recovery", perturbation_type="A")]
        for s in rows:
            s["old_log_probs"] = [-math.log(8)] * len(s["advantages"])
        set_loss_denominators(rows)
        denoms = [s["loss_denominator"] for s in rows]
        self.assertEqual(len(select_for_replay(rows)[0]), 4)
        set_loss_denominators(rows, use_kl_loss=False)
        self.assertEqual([s["loss_denominator"] for s in rows], denoms)
        self.assertTrue(all(s["kl_denominator"] == 0 for s in rows))
        kept, stats = select_for_replay(rows)
        self.assertEqual(kept, rows[1:])
        self.assertEqual(stats["skipped_zero_advantage_steps"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            result, weights = tiny_update(0, [kept], 5, Path(tmp).resolve())
        self.assertEqual((result["kl_tokens"], result["kl_loss"]), (0, 0.))
        theta = torch.zeros(8, requires_grad=True)
        expected = -8 * theta.softmax(0)[0] * (.90 * .1 / 3 + .09 * .3 + .01 * .6)
        expected.backward()
        self.assertAlmostEqual(result["policy_loss"], expected.item(), places=7)
        torch.testing.assert_close(weights, -theta.grad, atol=1e-7, rtol=1e-6)

    def test_grouped_policies_and_ordinary_kl_match_reference_gradient(self):
        import torch
        from torch.distributions import Categorical, kl_divergence

        # Type A has three groups. Type B has only ordinary steps. Two normal rows
        # have zero PPO advantage but the reference still supplies a gradient.
        rows = [dict(row([0., 0., 4.], [1, 1, 0]), loss_group="normal", perturbation_type="A"),
                dict(row([.1], [1]), loss_group="normal", perturbation_type="A"),
                dict(row([.3], [1]), perturbation_type="A"),
                dict(row([0., 0.], [1, 1]), perturbation_type="A"),
                dict(row([.6], [1]), loss_group="recovery", perturbation_type="A"),
                dict(row([0.], [1]), loss_group="normal", perturbation_type="B")]
        for s in rows:
            s["old_log_probs"] = [-2.07944154] * len(s["advantages"])
        self.assertEqual(set_loss_denominators(rows), dict(A=7, B=1))
        self.assertEqual([s["kl_denominator"] for s in rows], [4, 4, 0, 0, 0, 4])
        kept, stats = select_for_replay(rows)
        self.assertEqual(stats["replay_steps"], 5)
        self.assertEqual(stats["replay_tokens"], 6)
        theta = torch.zeros(8, requires_grad=True)
        ratio = theta.softmax(0)[0] * 8
        # The zero anchor is skipped, but its two tokens must remain in the mean.
        pg = -ratio * (.90 * .1 / 3 + .09 * .3 / 3 + .01 * .6) / 2
        kl = kl_divergence(Categorical(logits=theta), Categorical(logits=torch.arange(8) / 4))
        (pg + .01 * kl).backward()
        with tempfile.TemporaryDirectory() as tmp:
            metrics, weights = tiny_update(0, [kept], 8, Path(tmp).resolve())
        self.assertEqual(metrics["kl_tokens"], 4)
        self.assertAlmostEqual(metrics["kl_loss"], float(kl.detach()), places=6)
        self.assertAlmostEqual(metrics["policy_loss"], float(pg.detach()), places=7)
        torch.testing.assert_close(weights, -theta.grad, atol=1e-7, rtol=1e-6)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            shards = [kept[:2], kept[2:]]
            torch.multiprocessing.spawn(tiny_update, args=(shards, 8, work), nprocs=2, join=True)
            ranks = [json.loads((work / f"{i}.json").read_text()) for i in range(2)]
        self.assertEqual([r[0]["kl_tokens"] for r in ranks], [3, 1])
        self.assertAlmostEqual(sum(r[0]["kl_loss"] for r in ranks), metrics["kl_loss"], places=7)
        for _, values in ranks:
            torch.testing.assert_close(torch.tensor(values), -theta.grad, atol=1e-7, rtol=1e-6)

    def test_reference_kl_masks_positions_and_uses_the_full_distribution(self):
        import torch
        from uitars_gigpo.actor import _full_policy_kl
        # The first token has the same selected probability but different alternatives.
        p = torch.tensor([[[.5, .4, .1], [.2, .5, .3]]]).log().requires_grad_()
        q = torch.tensor([[[.5, .1, .4], [.7, .2, .1]]]).log()
        kl = _full_policy_kl(p.log_softmax(-1), q, torch.tensor([[True, False]]))
        self.assertAlmostEqual(kl.item(), .3 * math.log(4), places=6)
        kl.backward()
        self.assertGreater(float(p.grad[0, 0].abs().sum()), 0.)
        self.assertEqual(float(p.grad[0, 1].abs().sum()), 0.)

    def test_equal_type_loss_and_gradient_include_zero_rows_and_types(self):
        import torch

        # A has one valid token, B has five, C has only zero-advantage decisions.
        rows = [dict(row([.2, 0.], [1, 0]), perturbation_type="A"),
                dict(row([.6, .2, -.1], [1, 1, 1]), perturbation_type="B"),
                dict(row([0., 0.], [1, 1]), perturbation_type="B"),
                dict(row([0.], [1]), perturbation_type="C")]
        def update(batch, n):
            with tempfile.TemporaryDirectory() as tmp:
                return tiny_update(0, [batch], n, Path(tmp).resolve())

        # Compute an independent reference by averaging three unclipped, per-type SGD updates.
        reference = []
        for kind in ("A", "B", "C"):
            subset = [s for s in rows if s["perturbation_type"] == kind]
            result = update(subset, sum(sum(r["loss_mask"]) for r in subset))
            self.assertLess(result[0]["grad_norm_before_clip"], 1)
            reference.append(result)
        self.assertEqual(set_loss_denominators(rows), dict(A=1, B=5, C=1))
        kept, _ = select_for_replay(rows)
        self.assertEqual([r["loss_denominator"] for r in kept], [3, 15])
        actual, weights = update(kept, 7)
        self.assertAlmostEqual(actual["policy_loss"], sum(m["policy_loss"] for m, _ in reference) / 3, places=7)
        expected = sum(v for _, v in reference) / 3
        torch.testing.assert_close(weights, expected, atol=1e-7, rtol=1e-6)
        # The two ranks see disjoint types. Neither may renormalize its own subset.
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            shards = [[kept[0]], [kept[1]]]
            torch.multiprocessing.spawn(tiny_update, args=(shards, 7, work), nprocs=2, join=True)
            ranks = [json.loads((work / f"{i}.json").read_text()) for i in range(2)]
        self.assertEqual(ranks[0][1], ranks[1][1])
        self.assertAlmostEqual(sum(r[0]["policy_loss"] for r in ranks), actual["policy_loss"], places=7)
        torch.testing.assert_close(torch.tensor(ranks[0][1]), expected, atol=1e-7, rtol=1e-6)

    def test_filter_uses_exact_nonzero_on_unmasked_tokens_only(self):
        zero = row([0., -0., 42.], [1, 1, 0])
        tiny = row([1e-10, 0.], [1, 1])
        recovery = row([.45, .45], [1, 1])
        kept, stats = select_for_replay([zero, tiny, recovery])
        self.assertEqual(kept, [tiny, recovery])
        self.assertEqual(stats, dict(replay_steps=2, skipped_zero_advantage_steps=1, replay_tokens=4))
        self.assertEqual(select_for_replay([zero])[0], [])

    def test_sparse_replay_matches_full_verl_loss_gradient_and_update(self):
        import torch

        full = [row([0.] * 5, [1, 1, 1, 1, 0]), row([.45, .45], [1, 1]),
                row([0.], [1]), row([-.8, .6, .3, -.1], [1, 1, 1, 1]),
                row([.4, 0., 0.], [1, 0, 0])]
        kept, _ = select_for_replay(full)
        n = sum(sum(r["loss_mask"]) for r in full)
        def update(rows):
            with tempfile.TemporaryDirectory() as tmp:
                return tiny_update(0, [rows], n, Path(tmp).resolve())

        before, baseline = update(full)
        after, filtered = update(kept)
        self.assertGreater(before["grad_norm_before_clip"], 0)
        for key in ("grad_norm_before_clip", "policy_loss"):
            self.assertAlmostEqual(before[key], after[key], places=7)
        torch.testing.assert_close(baseline, filtered, atol=1e-7, rtol=1e-6)

    def test_dual_rank_sum_before_clipping_matches_one_rank(self):
        self._check_dual_rank_clipping(mixed=False)

    def test_mixed_uneven_shards_clip_after_type_weighting(self):
        self._check_dual_rank_clipping(mixed=True)

    def _check_dual_rank_clipping(self, mixed):
        import torch
        from uitars_gigpo.actor import split_replay

        steps = [row([-.8, .6, .3, -.1], [1, 1, 1, 1]), row([.45, .45], [1, 1]),
                 row([.4, 0., 0.], [1, 0, 0])]
        for step in steps:
            step["advantages"] = [v * 100 for v in step["advantages"]]
        if mixed:
            for step, kind in zip(steps, ("A", "B", "B"), strict=True):
                step["perturbation_type"] = kind
            zeros = [dict(row([0.] * 5, [1] * 5), perturbation_type=k) for k in ("A", "B")]
            self.assertEqual(set_loss_denominators(steps + zeros), dict(A=9, B=8))
        shards = split_replay(steps, 2)
        self.assertEqual(sorted(map(len, shards)), [1, 2])
        self.assertCountEqual([id(s) for part in shards for s in part], [id(s) for s in steps])
        with tempfile.TemporaryDirectory() as tmp:
            stats, weights = tiny_update(0, [steps], 17, Path(tmp).resolve())
        self.assertGreater(stats["grad_norm_before_clip"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            torch.multiprocessing.spawn(tiny_update, args=(shards, 17, work), nprocs=2, join=True)
            ranks = [json.loads((work / f"{i}.json").read_text()) for i in range(2)]
        self.assertAlmostEqual(sum(r[0]["policy_loss"] for r in ranks), stats["policy_loss"], places=5)
        self.assertEqual(ranks[0][1], ranks[1][1])
        for i, (local, _) in enumerate(ranks):
            self.assertEqual(local["replayed_steps"], len(shards[i]))
            self.assertAlmostEqual(local["grad_norm_before_clip"], stats["grad_norm_before_clip"], places=5)
        # With two different denominators, compare the entire unit-norm update after FP32 reductions.
        distributed = torch.tensor(ranks[0][1])
        if mixed:
            self.assertLess(torch.linalg.vector_norm(distributed - weights).item(), 1e-6)
        else:
            torch.testing.assert_close(distributed, weights, atol=2 * torch.finfo(weights.dtype).eps, rtol=0.)
