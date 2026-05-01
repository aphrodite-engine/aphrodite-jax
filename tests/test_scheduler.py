from aphrodite_jax.engine.scheduler import Scheduler
from aphrodite_jax.engine.sequence import Sequence
from aphrodite_jax.sampling_params import SamplingParams


class DummyConfig:
    max_num_seqs = 2
    max_num_batched_tokens = 8
    eos = -1
    kvcache_block_size = 4
    num_kvcache_blocks = 8


def test_scheduler_prefill_then_decode():
    Sequence.block_size = 4
    scheduler = Scheduler(DummyConfig())  # type: ignore[arg-type]
    seq = Sequence([1, 2, 3], SamplingParams(max_tokens=2, ignore_eos=True))
    scheduler.add(seq)

    scheduled, is_prefill = scheduler.schedule()
    assert is_prefill
    assert scheduled == [seq]
    assert seq.block_table
    scheduler.postprocess(scheduled, [4], is_prefill)
    assert seq.completion_token_ids == [4]

    scheduled, is_prefill = scheduler.schedule()
    assert not is_prefill
    assert scheduled == [seq]
    scheduler.postprocess(scheduled, [5], is_prefill)
    assert seq.is_finished
    assert seq.completion_token_ids == [4, 5]


def test_sampling_params_validation():
    assert SamplingParams(temperature=0.0).temperature == 0.0
    try:
        SamplingParams(temperature=-0.1)
    except ValueError as exc:
        assert "temperature" in str(exc)
    else:
        raise AssertionError("expected temperature validation failure")
