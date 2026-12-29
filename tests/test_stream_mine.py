"""Focused tests for `tga_algzoo.stream_mine` (n-gram mining, large vocab, merging, rare batching)."""

from __future__ import annotations

import copy
import inspect

import numpy as np
import torch

from tga_algzoo.etaoin import asm
from tga_algzoo.analysis import stream_mine


def _make_ngram_detector_listing(
    vocab: int = 8,
    seq_len: int = 12,
    tok_l1_a: int = 1,
    tok_l2: int = 2,
    tok_l3: int = 3,
    tok_l1_b: int = 4,
    tok_cur: int = 5,
    readout: str = "all",
    n_layers: int = 1,
) -> asm.Listing:
    """Build a tiny causal `bgdn` (`conv_size=4`) listing whose L0 MLP units detect exact n-grams:

    - L0 MLP 0: adjacent bigram `(1, 0)` = `(tok_l1_a, tok_cur)`
    - L0 MLP 1: skip-1 bigram `(2, 0)` = `(tok_l2, tok_cur)`
    - L0 MLP 2: skip-2 bigram `(3, 0)` = `(tok_l3, tok_cur)`
    - L0 MLP 3: shifted bigram `(2, 1)` = `(tok_l2, tok_l1_b)`
    - L0 MLP 4: adjacent trigram `(2, 1, 0)` = `(tok_l2, tok_l1_b, tok_cur)`
    """
    d = 16
    H, D, M = 1, 5, 5

    # Sparse orthogonal slots for the 5 tracked tokens + constant bias channel 8
    embed = np.zeros((vocab, d), dtype=np.float32)
    embed[:, 8] = 1.0
    embed[tok_l1_a, 0] = 1.0
    embed[tok_l2, 1] = 1.0
    embed[tok_l3, 2] = 1.0
    embed[tok_l1_b, 3] = 1.0
    embed[tok_cur, 4] = 1.0

    # Background tokens get a small orthogonal coordinate so rms_norm is well-conditioned
    embed[:, 9] = 0.25

    def _make_empty_layer() -> asm.Layer:
        return asm.Layer(
            mixer="bgdn",
            q=np.zeros((H, D, d), dtype=np.float32),
            k=np.zeros((H, D, d), dtype=np.float32),
            B=np.eye(D, dtype=np.float32)[None],
            ov=np.zeros((H, D, 3, d), dtype=np.float32),
            mlp=np.zeros((M, 3, d), dtype=np.float32),
            a_read=np.zeros((H, d), dtype=np.float32),
            b_read=np.zeros((H, d), dtype=np.float32),
            A_log=np.zeros((H,), dtype=np.float32),
            dt_bias=np.zeros((H,), dtype=np.float32),
            q_conv=np.zeros((H, D, 4), dtype=np.float32),
            k_conv=np.zeros((H, D, 4), dtype=np.float32),
            v_conv=np.zeros((H, D, 4), dtype=np.float32),
        )

    ly0 = _make_empty_layer()
    # Memoryless instantaneous bGDN step: decay alpha -> 0, write rate beta -> 1, q = k = e_0
    ly0.A_log[:] = 4.0
    ly0.dt_bias[:] = 4.0
    ly0.b_read[0, 8] = 8.0
    ly0.q[0, 0, 8] = 1.0
    ly0.k[0, 0, 8] = 1.0
    ly0.q_conv[0, 0, 3] = 2.0
    ly0.k_conv[0, 0, 3] = 2.0

    # Channel 4 is an always-on RMSNorm stabilizer (gate=0 so it writes nothing to residual)
    ly0.ov[0, 4, 1, 8] = 1.0
    ly0.v_conv[0, 4, 3] = 1.0

    # 4 value channels shift the 4 past-token indicators into residual dims 10..13 at lag 1/2/3/1
    # Note: `ly.ov[h, c]` rows are `[gate_read, val_read, write]`, and conv1d kernel indices
    # `[0, 1, 2, 3]` correspond to lags `[3, 2, 1, 0]`.
    chan_specs = [
        (0, 0, 2, 10),  # lag 1 of tok_l1_a -> dim 10
        (1, 1, 1, 11),  # lag 2 of tok_l2   -> dim 11
        (2, 2, 0, 12),  # lag 3 of tok_l3   -> dim 12
        (3, 3, 2, 13),  # lag 1 of tok_l1_b -> dim 13
    ]
    for c, in_dim, k_pos, out_dim in chan_specs:
        ly0.ov[0, c, 0, 8] = 8.0            # output gate ~ sigmoid(large) ~ 1
        ly0.ov[0, c, 1, in_dim] = 1.0       # v_read
        ly0.ov[0, c, 2, out_dim] = 0.65     # write ~1.0 into out_dim when active
        ly0.v_conv[0, c, k_pos] = 1.0

    # L0 MLP units: exact conjunctions of (past_dim, cur_dim) or (lag2, lag1, cur)
    # MLP 0: (1, 0) = (tok_l1_a, tok_cur)
    ly0.mlp[0, 0, 10] = 4.0
    ly0.mlp[0, 1, 4] = 4.0
    ly0.mlp[0, 2, 14] = 1.0

    # MLP 1: (2, 0) = (tok_l2, tok_cur)
    ly0.mlp[1, 0, 11] = 4.0
    ly0.mlp[1, 1, 4] = 4.0
    ly0.mlp[1, 2, 14] = 1.0

    # MLP 2: (3, 0) = (tok_l3, tok_cur)
    ly0.mlp[2, 0, 12] = 4.0
    ly0.mlp[2, 1, 4] = 4.0
    ly0.mlp[2, 2, 14] = 1.0

    # MLP 3: (2, 1) = (tok_l2, tok_l1_b)
    ly0.mlp[3, 0, 11] = 4.0
    ly0.mlp[3, 1, 13] = 4.0
    ly0.mlp[3, 2, 14] = 1.0

    # MLP 4: (2, 1, 0) = (tok_l2, tok_l1_b, tok_cur)
    # Thresholded gate: positive ONLY when dims 11, 13, and 4 are all active simultaneously!
    ly0.mlp[4, 0, 11] = 8.0
    ly0.mlp[4, 0, 13] = 8.0
    ly0.mlp[4, 0, 4] = 8.0
    ly0.mlp[4, 0, 8] = -18.0
    ly0.mlp[4, 1, 4] = 4.0
    ly0.mlp[4, 2, 15] = 1.0

    layers = [ly0]
    for _ in range(1, n_layers):
        ly_hi = _make_empty_layer()
        # Simple layer-1 MLP detector on token `tok_cur`
        ly_hi.mlp[0, 0, 4] = 4.0
        ly_hi.mlp[0, 1, 4] = 4.0
        ly_hi.mlp[0, 2, 15] = 1.0
        # Second unit in layer 1 on `tok_l1_a` (to be pruned in merge test)
        ly_hi.mlp[1, 0, 0] = 4.0
        ly_hi.mlp[1, 1, 0] = 4.0
        ly_hi.mlp[1, 2, 15] = 1.0
        layers.append(ly_hi)

    reads = np.zeros((vocab, d), dtype=np.float32)
    reads[0, 14] = 1.0
    reads[1, 15] = 1.0

    return asm.Listing(
        arch="bgdn",
        n=seq_len,
        readout=readout,
        causal=True,
        pos_embed=False,
        heads=H,
        head_dim=D,
        mlp_dim=M,
        d=d,
        vocab=vocab,
        out=vocab,
        conv_size=4,
        embed=embed,
        pos=np.zeros((seq_len, d), dtype=np.float32),
        layers=layers,
        reads=reads,
    )


def test_ngram_bigram_skip_shifted_and_trigram_recovery():
    """Verify exact recovery of `(1, 0)`, `(2, 0)`, `(3, 0)`, `(2, 1)`, and `(2, 1, 0)` triggers
    when constituent unigrams are frequent (~12.5%) so unigram precision is low."""
    sig = inspect.signature(stream_mine.mine_streaming_corpus)
    assert sig.parameters["max_events_per_unit"].default == 384
    assert sig.parameters["mine_ngrams"].default is True
    assert sig.parameters["top_k_ngrams"].default == 8

    lst = _make_ngram_detector_listing(vocab=8, seq_len=16)
    rng = np.random.default_rng(101)
    # 256 docs x 16 tokens = 4096 tokens, uniform over 0..7 (~512 occurrences per unigram)
    x_np = rng.integers(0, 8, size=(256, 16), dtype=np.int64)
    # Also inject a few guaranteed trigram occurrences so count >= 3 even on tiny corpora
    for di in range(12):
        x_np[di * 10, 5:8] = [2, 4, 5]
    x_stream = torch.from_numpy(x_np)

    st = stream_mine.mine_streaming_corpus(
        lst,
        x_stream,
        chunk_size=64,
        fire_z=2.5,
        min_fire_count=3,
        device="cpu",
        dtype=torch.float32,
    )

    expected = [
        (0, (1, 0), (1, 5)),        # adjacent bigram
        (1, (2, 0), (2, 5)),        # skip-1 bigram
        (2, (3, 0), (3, 5)),        # skip-2 bigram
        (3, (2, 1), (2, 4)),        # shifted bigram
        (4, (2, 1, 0), (2, 4, 5)),  # adjacent trigram
    ]
    for unit_idx, pat, want_toks in expected:
        key = (0, "mlp", unit_idx, 1, pat)
        assert key in st.ngram_triggers, f"Missing n-gram trigger for unit {unit_idx} pattern {pat}"
        top_toks, prec, rec = st.ngram_triggers[key][0]
        assert top_toks == want_toks, f"Unit {unit_idx} {pat}: expected {want_toks}, got {top_toks}"
        assert prec >= 0.95, f"Unit {unit_idx} {pat}: low precision {prec}"
        assert rec >= 0.95, f"Unit {unit_idx} {pat}: low recall {rec}"

    # Verify constituent unigram precision is genuinely low (cannot explain the unit alone)
    u0_lag0 = st.lag_triggers.get((0, "mlp", 0, 1, 0), [])
    assert u0_lag0 and u0_lag0[0][1] < 0.25

    # Verify `mine_ngrams=False` skips n-gram mining cleanly
    st_no_ng = stream_mine.mine_streaming_corpus(
        lst,
        x_stream,
        chunk_size=64,
        mine_ngrams=False,
        device="cpu",
        dtype=torch.float32,
    )
    assert st_no_ng.ngram_triggers == {}

    # Verify Bayes scaling stays accurate when `max_events_per_unit` caps a frequent unit
    st_capped = stream_mine.mine_streaming_corpus(
        lst,
        x_stream,
        chunk_size=64,
        fire_z=2.5,
        min_fire_count=3,
        max_events_per_unit=16,
        device="cpu",
        dtype=torch.float32,
    )
    top_cap, prec_cap, rec_cap = st_capped.ngram_triggers[(0, "mlp", 0, 1, (1, 0))][0]
    assert top_cap == (1, 5) and prec_cap >= 0.90 and rec_cap >= 0.95


def test_ngram_readout_last_end_to_end():
    """Verify `readout='last'` uses only final-position corpus denominators for last-layer sites."""
    d, V, n = 16, 8, 8
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    # MLP 0 fires at the last token whenever the last token is `5`; plant (1, 5) at the last 2
    # tokens of 16 docs and (1, 5) earlier in all docs to verify last-only denominator = 16!
    ly.mlp[0, 0, 5] = 4.0
    ly.mlp[0, 1, 5] = 4.0
    ly.mlp[0, 2, 0] = 1.0
    embed = np.eye(V, d, dtype=np.float32)
    lst_last = asm.Listing(
        arch="btga",
        n=n,
        readout="last",
        causal=True,
        pos_embed=False,
        heads=1,
        head_dim=2,
        mlp_dim=2,
        d=d,
        vocab=V,
        out=V,
        embed=embed,
        pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly],
        reads=np.eye(V, d, dtype=np.float32),
    )
    rng = np.random.default_rng(404)
    x_np = rng.integers(0, 5, size=(64, n), dtype=np.int64)
    # Earlier positions contain (1, 5) everywhere (should NOT dilute last-position denominator!)
    x_np[:, 1] = 1
    x_np[:, 2] = 5
    # Only the first 16 docs have (1, 5) at the final two positions (n-2, n-1)
    x_np[:16, n - 2] = 1
    x_np[:16, n - 1] = 5
    st = stream_mine.mine_streaming_corpus(
        lst_last, torch.from_numpy(x_np), chunk_size=32, fire_z=1.5, device="cpu", dtype=torch.float32
    )
    key = (0, "mlp", 0, 1, (1, 0))
    assert key in st.ngram_triggers
    top_toks, prec, rec = st.ngram_triggers[key][0]
    assert top_toks == (1, 5)
    assert prec >= 0.99 and rec >= 0.99


def test_ngram_large_vocab_overflow_free_and_last_readout():
    """Verify overflow-free trigram packing/lookup at V=60,000, void fallback at V>2,000,000,
    and exact `readout='last'` denominator handling."""
    V = 60_000
    t2, t1, t0 = 59_997, 59_998, 59_999
    lst = _make_ngram_detector_listing(
        vocab=V,
        seq_len=10,
        tok_l1_a=59_995,
        tok_l2=t2,
        tok_l3=59_996,
        tok_l1_b=t1,
        tok_cur=t0,
        readout="all",
    )

    rng = np.random.default_rng(202)
    x_np = rng.integers(0, V - 10, size=(64, 10), dtype=np.int64)
    # Sprinkle frequent individual constituent tokens AND 12 exact trigrams (t2, t1, t0)
    for di in range(64):
        x_np[di, 1] = t2
        x_np[di, 4] = t1
        x_np[di, 8] = t0
    for di in range(12):
        x_np[di * 5, 3:6] = [t2, t1, t0]
    x_stream = torch.from_numpy(x_np)

    st = stream_mine.mine_streaming_corpus(
        lst,
        x_stream,
        chunk_size=32,
        fire_z=2.5,
        min_fire_count=3,
        device="cpu",
        dtype=torch.float32,
    )
    tri_key = (0, "mlp", 4, 1, (2, 1, 0))
    assert tri_key in st.ngram_triggers
    top_toks, prec, rec = st.ngram_triggers[tri_key][0]
    assert top_toks == (t2, t1, t0)
    assert prec >= 0.99 and rec >= 0.99

    # Direct unit test of the `V > 2_000_000` structured-void fallback path (would overflow int64!)
    V_huge = 2_500_000
    assert not stream_mine._can_pack_int64(3, V_huge)
    x_huge = np.array(
        [
            [2_499_990, 2_499_991, 2_499_992, 10],
            [2_499_990, 2_499_991, 2_499_992, 20],
            [5, 2_499_991, 2_499_992, 30],
        ],
        dtype=np.int64,
    )
    corp_keys, corp_cnts, is_i64 = stream_mine._build_corpus_ngram_table(
        x_huge, (2, 1, 0), V_huge, last_only=False
    )
    assert not is_i64
    q_packed, q_i64 = stream_mine._pack_ngram_cols(
        [np.array([2_499_990]), np.array([2_499_991]), np.array([2_499_992])], V_huge
    )
    assert not q_i64
    idx = np.searchsorted(corp_keys, q_packed)
    assert idx[0] < corp_keys.size and corp_keys[idx[0]] == q_packed[0]
    assert int(corp_cnts[idx[0]]) == 2
    assert stream_mine._unpack_ngram_slice(corp_keys[idx], 3, V_huge, is_i64) == [
        (2_499_990, 2_499_991, 2_499_992)
    ]

    # Verify `last_only=True` corpus table counts only the final position `t = seq_len - 1`
    ck_last, cc_last, i64_last = stream_mine._build_corpus_ngram_table(
        x_huge, (2, 1, 0), V_huge, last_only=True
    )
    assert int(cc_last.sum()) == 3
    unpacked_last = stream_mine._unpack_ngram_slice(ck_last, 3, V_huge, i64_last)
    assert (2_499_991, 2_499_992, 10) in unpacked_last
    assert (2_499_990, 2_499_991, 2_499_992) not in unpacked_last


def test_merge_stream_stats_preserves_lower_and_updates_upper():
    """Verify `merge_stream_stats` preserves lower layers untouched and replaces upper layers
    (including removing stale triggers from units pruned in the re-mined upper layer)."""
    lst = _make_ngram_detector_listing(vocab=8, seq_len=12, n_layers=2)
    rng = np.random.default_rng(303)
    x_np = rng.integers(0, 8, size=(128, 12), dtype=np.int64)
    for di in range(10):
        x_np[di * 10, 4:7] = [2, 4, 5]
    x_stream = torch.from_numpy(x_np)

    base = stream_mine.mine_streaming_corpus(
        lst, x_stream, chunk_size=32, fire_z=2.0, device="cpu", dtype=torch.float32
    )
    assert 0 in base.mlp_mean and 1 in base.mlp_mean
    assert (1, "mlp", 1, 1, 0) in base.lag_triggers
    assert (0, "mlp", 0, 1, (1, 0)) in base.ngram_triggers

    # Prune L1 MLP 1 completely and re-mine ONLY layer 1
    lst_pruned = copy.deepcopy(lst)
    lst_pruned.layers[1].mlp[1] = 0.0
    updated = stream_mine.mine_streaming_corpus(
        lst_pruned,
        x_stream,
        layers=[1],
        chunk_size=32,
        fire_z=2.0,
        device="cpu",
        dtype=torch.float32,
    )
    assert 0 not in updated.mlp_mean and 1 in updated.mlp_mean
    assert (1, "mlp", 1, 1, 0) not in updated.lag_triggers

    merged = stream_mine.merge_stream_stats(base, updated)

    # Lower layer 0 preserved identically
    assert np.array_equal(merged.ov_mean[0], base.ov_mean[0])
    assert np.array_equal(merged.mlp_mean[0], base.mlp_mean[0])
    assert merged.ngram_triggers[(0, "mlp", 0, 1, (1, 0))] == base.ngram_triggers[(0, "mlp", 0, 1, (1, 0))]
    assert {k: v for k, v in merged.lag_triggers.items() if k[0] == 0} == {
        k: v for k, v in base.lag_triggers.items() if k[0] == 0
    }

    # Upper layer 1 replaced cleanly (stale trigger for pruned L1 MLP 1 is gone)
    assert np.array_equal(merged.mlp_max_abs[1], updated.mlp_max_abs[1])
    assert float(merged.mlp_max_abs[1][1]) == 0.0
    assert (1, "mlp", 1, 1, 0) not in merged.lag_triggers
    assert (1, "mlp", 1) not in merged.unit_active_docs
    assert (1, "mlp", 0, 1, 0) in merged.lag_triggers

    # Original `base` was not mutated
    assert (1, "mlp", 1, 1, 0) in base.lag_triggers


def test_build_rare_unit_batches_skips_zeroed_max_abs_units():
    """Verify `build_rare_unit_batches` skips units with `max_abs <= 1e-6` even if stale
    fire_rate / unit_active_docs metadata exist."""
    x_stream = torch.arange(64 * 8, dtype=torch.long).reshape(64, 8) % 16
    stats = stream_mine.StreamCorpusStats(
        n_docs=64,
        seq_len=8,
        n_tokens=512,
        vocab=16,
        tok_counts=np.full(16, 32, dtype=np.int64),
        ov_fire_rate={0: np.array([0.005, 0.005], dtype=np.float32)},
        ov_max_abs={0: np.array([1e-7, 2.5], dtype=np.float32)},
        mlp_fire_rate={0: np.array([0.004, 0.006], dtype=np.float32)},
        mlp_max_abs={0: np.array([0.0, 1.8], dtype=np.float32)},
        unit_active_docs={
            (0, "ov", 0): np.array([0, 1, 2, 3], dtype=np.int32),
            (0, "ov", 1): np.array([4, 5, 6, 7], dtype=np.int32),
            (0, "mlp", 0): np.array([8, 9, 10, 11], dtype=np.int32),
            (0, "mlp", 1): np.array([12, 13, 14, 15], dtype=np.int32),
        },
        ov_head_dim={0: 2},
    )

    batches = stream_mine.build_rare_unit_batches(
        x_stream, stats, layer=0, max_fire_rate=0.02, batch_docs=16, max_batches=2, seed=0
    )
    assert len(batches) == 1
    covered, x_b = batches[0]
    assert x_b.shape == (16, 8)
    assert "L0 OV 0.0" not in covered
    assert "L0 MLP 0" not in covered
    assert "L0 OV 0.1" in covered
    assert "L0 MLP 1" in covered


def _assert_stream_stats_equal(a: stream_mine.StreamCorpusStats, b: stream_mine.StreamCorpusStats) -> None:
    assert a.n_docs == b.n_docs
    assert a.seq_len == b.seq_len
    assert a.n_tokens == b.n_tokens
    assert a.vocab == b.vocab
    assert np.array_equal(a.tok_counts, b.tok_counts)
    assert a.ov_head_dim == b.ov_head_dim
    for attr in (
        "ov_mean",
        "ov_std",
        "ov_max_abs",
        "ov_fire_rate",
        "mlp_mean",
        "mlp_std",
        "mlp_max_abs",
        "mlp_fire_rate",
        "unit_active_docs",
    ):
        da = getattr(a, attr)
        db = getattr(b, attr)
        assert da.keys() == db.keys(), f"{attr} keys differ"
        for k in da:
            assert np.array_equal(da[k], db[k]), f"{attr}[{k}] values differ"
    assert a.lag_triggers == b.lag_triggers
    assert a.ngram_triggers == b.ngram_triggers


def test_inject_fn_matches_inject_resid_and_memoizes_pass1():
    """Verify streaming `inject_fn` produces bit-for-bit identical `StreamCorpusStats` to full
    `inject_resid`, calls `inject_fn` exactly once per chunk (Pass-1 calibration memoized for
    Pass 2), handles non-divisible tail chunks, and yields to `inject_resid` when both are passed."""
    lst = _make_ngram_detector_listing(vocab=8, seq_len=12, n_layers=2)
    n_docs, seq_len = 200, 12  # 7 chunks at chunk_size=32 (tail chunk has 8 docs)
    rng = np.random.default_rng(505)
    x_np = rng.integers(0, 8, size=(n_docs, seq_len), dtype=np.int64)
    for di in range(15):
        x_np[di * 12, 4:7] = [2, 4, 5]
    x_stream = torch.from_numpy(x_np)

    g = torch.Generator().manual_seed(77)
    full_inj = {
        (0, "mlp"): torch.randn((n_docs, seq_len, lst.d), generator=g, dtype=torch.float32) * 0.35,
        (1, "attn"): torch.randn((n_docs, seq_len, lst.d), generator=g, dtype=torch.float32) * 0.25,
    }

    st_full = stream_mine.mine_streaming_corpus(
        lst,
        x_stream,
        chunk_size=32,
        fire_z=2.0,
        min_fire_count=3,
        inject_resid=full_inj,
        device="cpu",
        dtype=torch.float32,
    )

    calls: list[tuple[int, int]] = []

    def _inject_fn(s: int, e: int) -> dict[tuple[int, str], torch.Tensor]:
        calls.append((s, e))
        return {k: v[s:e].clone() for k, v in full_inj.items()}

    st_fn = stream_mine.mine_streaming_corpus(
        lst,
        x_stream,
        chunk_size=32,
        fire_z=2.0,
        min_fire_count=3,
        inject_fn=_inject_fn,
        device="cpu",
        dtype=torch.float32,
    )

    _assert_stream_stats_equal(st_full, st_fn)

    expected_chunks = [(s, min(n_docs, s + 32)) for s in range(0, n_docs, 32)]
    assert len(calls) == len(expected_chunks), f"Expected 1 call per chunk, got {calls}"
    assert sorted(calls) == expected_chunks
    assert len(set(calls)) == len(expected_chunks)

    # Verify `inject_resid` takes precedence when both are supplied
    calls_both: list[tuple[int, int]] = []

    def _never_called(s: int, e: int) -> dict[tuple[int, str], torch.Tensor]:
        calls_both.append((s, e))
        return {}

    st_both = stream_mine.mine_streaming_corpus(
        lst,
        x_stream,
        chunk_size=32,
        fire_z=2.0,
        min_fire_count=3,
        inject_resid=full_inj,
        inject_fn=_never_called,
        device="cpu",
        dtype=torch.float32,
    )
    assert calls_both == []
    _assert_stream_stats_equal(st_full, st_both)

    # Verify `inject_fn` returning `None` is also memoized across Pass 1 -> Pass 2
    none_calls: list[tuple[int, int]] = []

    def _none_fn(s: int, e: int) -> None:
        none_calls.append((s, e))
        return None

    st_none = stream_mine.mine_streaming_corpus(
        lst,
        x_stream,
        chunk_size=32,
        fire_z=2.0,
        min_fire_count=3,
        inject_fn=_none_fn,
        device="cpu",
        dtype=torch.float32,
    )
    assert len(none_calls) == len(expected_chunks)
    assert len(set(none_calls)) == len(expected_chunks)
    st_plain = stream_mine.mine_streaming_corpus(
        lst,
        x_stream,
        chunk_size=32,
        fire_z=2.0,
        min_fire_count=3,
        device="cpu",
        dtype=torch.float32,
    )
    _assert_stream_stats_equal(st_plain, st_none)


def test_ngram_void_fallback_matches_int64_end_to_end(monkeypatch):
    """Verify presorted per-unit n-gram aggregation produces identical results on the `np.void`
    fallback path (`>i8`) and the `int64` packed path."""
    lst = _make_ngram_detector_listing(vocab=8, seq_len=16)
    rng = np.random.default_rng(606)
    x_np = rng.integers(0, 8, size=(128, 16), dtype=np.int64)
    for di in range(12):
        x_np[di * 10, 5:8] = [2, 4, 5]
    x_stream = torch.from_numpy(x_np)

    st_i64 = stream_mine.mine_streaming_corpus(
        lst, x_stream, chunk_size=32, fire_z=2.5, min_fire_count=3, device="cpu", dtype=torch.float32
    )

    monkeypatch.setattr(stream_mine, "_MAX_INT64_PACK_BIGRAM_VOCAB", 4)
    monkeypatch.setattr(stream_mine, "_MAX_INT64_PACK_TRIGRAM_VOCAB", 4)
    st_void = stream_mine.mine_streaming_corpus(
        lst, x_stream, chunk_size=32, fire_z=2.5, min_fire_count=3, device="cpu", dtype=torch.float32
    )

    _assert_stream_stats_equal(st_i64, st_void)
    assert st_void.ngram_triggers[(0, "mlp", 4, 1, (2, 1, 0))][0][0] == (2, 4, 5)


def test_slice_inject_resid_preserves_1d_and_2d_tensors():
    """`_slice_inject_resid` slices only 3D `[B, T, d]` tensors and never mangles 1D `(d,)` or 2D `(T, d)`."""
    lst = _make_ngram_detector_listing(vocab=8, seq_len=12)
    v1 = torch.arange(lst.d, dtype=torch.float32)
    v2 = torch.arange(12 * lst.d, dtype=torch.float32).reshape(12, lst.d)
    v3 = torch.arange(20 * 12 * lst.d, dtype=torch.float32).reshape(20, 12, lst.d)
    inj = {(0, "attn"): v1, (0, "mlp"): v2, (1, "attn"): v3}

    sliced = stream_mine._slice_inject_resid(
        inj, lst, s=2, e=6, n_docs_raw=20, seq_len=12, dev=torch.device("cpu"), dt=torch.float32
    )
    assert sliced is not None
    assert sliced[(0, "attn")].shape == (lst.d,)
    assert torch.equal(sliced[(0, "attn")], v1)
    assert sliced[(0, "mlp")].shape == (12, lst.d)
    assert torch.equal(sliced[(0, "mlp")], v2)
    assert sliced[(1, "attn")].shape == (4, 12, lst.d)
    assert torch.equal(sliced[(1, "attn")], v3[2:6])


def test_mine_streaming_corpus_shifted_moments_high_dc_fp32():
    """Shifted-moment accumulation avoids FP32 catastrophic cancellation on high-DC units."""
    import math

    from tga_algzoo.etaoin import interp

    lst = _make_ngram_detector_listing(vocab=8, seq_len=8)
    rng = np.random.default_rng(707)
    x_np = rng.integers(0, 8, size=(64, 8), dtype=np.int64)
    x_stream = torch.from_numpy(x_np)

    # Build a unit with constant-norm embeddings so channel 8 is exact constant after RMSNorm
    # and channel 4 gives a small O(1) variation on top of a ~50,000 DC mean (mean/std > 1e4).
    lst_dc = copy.deepcopy(lst)
    lst_dc.embed[:] = 0.0
    lst_dc.embed[:, 8] = 1.0
    lst_dc.embed[:, 9] = 1.0
    eps_sig = 1e-2
    lst_dc.embed[5, 4] = eps_sig
    lst_dc.embed[5, 9] = math.sqrt(1.0 - eps_sig * eps_sig)
    lst_dc.layers[0].ov[:] = 0.0
    lst_dc.layers[0].mlp[:] = 0.0
    lst_dc.layers[0].mlp[0, 0, 8] = 80.0
    lst_dc.layers[0].mlp[0, 1, 8] = 80.0
    lst_dc.layers[0].mlp[0, 1, 4] = 0.1
    lst_dc.layers[0].mlp[0, 2, 14] = 1.0

    run_ref = interp.interpret(lst_dc, x_stream, dtype=torch.float32)
    a_ref = run_ref.layers[0]["mlp"][:, :, 0].double()
    ref_mean = float(a_ref.mean().item())
    ref_std = float(a_ref.std(correction=0).item())
    assert ref_mean > 10_000.0 and ref_mean / ref_std > 1e4

    st = stream_mine.mine_streaming_corpus(
        lst_dc, x_stream, chunk_size=16, fire_z=2.0, device="cpu", dtype=torch.float32
    )
    assert abs(float(st.mlp_mean[0][0]) - ref_mean) / ref_mean < 1e-5
    assert abs(float(st.mlp_std[0][0]) - ref_std) / ref_std < 1e-3

    # Also test actual FP32 accumulation on MPS if available (and verify shifted vs naive FP32)
    if torch.backends.mps.is_available():
        st_mps = stream_mine.mine_streaming_corpus(
            lst_dc, x_stream, chunk_size=16, fire_z=2.0, device="mps", dtype=torch.float32
        )
        assert abs(float(st_mps.mlp_mean[0][0]) - ref_mean) / ref_mean < 1e-5
        assert abs(float(st_mps.mlp_std[0][0]) - ref_std) / ref_std < 1e-2

    a_f32 = a_ref.float().reshape(-1)
    naive_var = float(((a_f32.square().mean()) - a_f32.mean().square()).item())
    sh = a_f32[:128].mean()
    diff = a_f32 - sh
    shifted_std = float(((diff.square().mean()) - diff.mean().square()).clamp_min(0.0).sqrt().item())
    assert abs(shifted_std - ref_std) / ref_std < 1e-3
    assert abs(math.sqrt(max(naive_var, 0.0)) - ref_std) / ref_std > 0.5


def test_mine_streaming_corpus_rejects_float_x_stream():
    """`mine_streaming_corpus` raises a clear ValueError on floating-point `x_stream`."""
    import pytest

    lst = _make_ngram_detector_listing(vocab=8, seq_len=8)
    x_float = torch.randn((8, 8), dtype=torch.float32)
    with pytest.raises(ValueError, match="integer token IDs"):
        stream_mine.mine_streaming_corpus(lst, x_float, device="cpu")

