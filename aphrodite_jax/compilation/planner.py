from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AttentionPlan:
    kv_len: int
    page_size: int
    k_splits: int
    pages_per_compute_block: int


class ShapePlanner:
    def __init__(
        self,
        *,
        max_model_len: int,
        prefill_buckets: tuple[int, ...],
        decode_bucket_size: int,
        decode_min_bucket: int,
    ) -> None:
        self.max_model_len = max_model_len
        self.prefill_buckets = tuple(sorted(set(prefill_buckets)))
        self.decode_bucket_size = decode_bucket_size
        self.decode_min_bucket = decode_min_bucket

    def prefill_bucket(self, num_tokens: int) -> int:
        if num_tokens <= 0:
            raise ValueError("num_tokens must be positive")
        for bucket in self.prefill_buckets:
            if num_tokens <= bucket:
                return min(bucket, self.max_model_len)
        return min(num_tokens, self.max_model_len)

    def decode_kv_bucket(self, required_kv_len: int) -> int:
        if required_kv_len <= 0:
            raise ValueError("required_kv_len must be positive")
        bucket = max(
            self.decode_min_bucket,
            ((required_kv_len + self.decode_bucket_size - 1) // self.decode_bucket_size)
            * self.decode_bucket_size,
        )
        return min(self.max_model_len, bucket)

    def attention_plan(self, kv_len: int) -> AttentionPlan:
        if kv_len <= 0:
            raise ValueError("kv_len must be positive")
        if kv_len <= 5120:
            return self._attention_plan(kv_len, page_size=16, desired_k_splits=80, pages_per_compute_block=2)
        if kv_len <= 9216:
            return self._attention_plan(kv_len, page_size=8, desired_k_splits=32, pages_per_compute_block=4)
        if kv_len <= 17408:
            return self._attention_plan(kv_len, page_size=16, desired_k_splits=32, pages_per_compute_block=2)
        return self._attention_plan(kv_len, page_size=16, desired_k_splits=32, pages_per_compute_block=4)

    def _attention_plan(
        self,
        kv_len: int,
        *,
        page_size: int,
        desired_k_splits: int,
        pages_per_compute_block: int,
    ) -> AttentionPlan:
        if kv_len % page_size:
            raise ValueError(f"kv_len={kv_len} must be divisible by page_size={page_size}")
        pages = kv_len // page_size
        for k_splits in range(min(desired_k_splits, pages), 0, -1):
            if pages % k_splits:
                continue
            pages_per_partition = pages // k_splits
            if pages_per_partition % pages_per_compute_block == 0:
                return AttentionPlan(kv_len, page_size, k_splits, pages_per_compute_block)
        raise ValueError(
            "No valid paged-attention split plan for "
            f"kv_len={kv_len}, page_size={page_size}, "
            f"pages_per_compute_block={pages_per_compute_block}"
        )
