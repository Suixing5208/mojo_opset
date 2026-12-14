"""Token-aligned C2 pooling and ordered FP32 ring updates for Ascend."""

import triton
import triton.language as tl

STATE_RING_ROWS = 32


@triton.jit
def _pool_pair(k0, k1, s0, s1):
    peak = tl.maximum(s0, s1)
    a = tl.exp(s0 - peak)
    b = tl.exp(s1 - peak)
    inv = 1.0 / (a + b)
    return ((a * inv) * k0 + (b * inv) * k1).to(tl.bfloat16)


@triton.jit(do_not_specialize=['requests', 'blocks', 'chunks'])
def _pool_kernel(K, S, C, M, O, P, I, TAIL, requests, blocks, chunks,
                 D: tl.constexpr, PAIRS: tl.constexpr, RING: tl.constexpr, GATHER: tl.constexpr):
    col = tl.arange(0, D)
    for job in range(tl.program_id(0), requests * chunks, tl.num_programs(0)):
        if TAIL is not None:
            r = job % requests
            first = (job // requests) * PAIRS
        else:
            r = job // chunks
            first = (job % chunks) * PAIRS
        block = tl.load(M + 4 * requests + r)
        used = tl.load(M + requests + r)
        if (block > 0) & (block < blocks) & (used > 2 * first):
            start = tl.load(M + r)
            base = tl.load(M + 3 * requests + r).to(tl.int64)
            odd = start & 1
            # Only the first pair at an odd start needs a nonlocal predecessor.
            if (first == 0) & (odd != 0):
                pos = (block.to(tl.int64) * RING + ((start - 1) % RING)) * (2 * D)
                history = C + pos
                if GATHER:
                    idx = tl.load(I + r)
                    if idx >= 0:
                        history = P + idx * (2 * D)
                dst = base * D + col
                pooled = _pool_pair(tl.load(history + col), tl.load(K + dst),
                                    tl.load(history + D + col), tl.load(S + dst))
                tl.store(O + dst, pooled)
            # Keep the wide page offset scalar and the DMA tile affine.
            offset = (base + 2 * first + odd) * D
            pairs = tl.arange(0, PAIRS)
            mask = (pairs < (used - odd) // 2 - first)[:, None]
            ix = pairs[:, None] * (2 * D) + col[None, :]
            k0 = tl.load(K + offset + ix, mask, 0.0)
            s0 = tl.load(S + offset + ix, mask, 0.0)
            k1 = tl.load(K + offset + D + ix, mask, 0.0)
            s1 = tl.load(S + offset + D + ix, mask, 0.0)
            tl.store(O + offset + D + ix, _pool_pair(k0, k1, s0, s1), mask)
            if TAIL is not None:
                if (odd == 0) & (used >= RING) & (used % (2 * PAIRS) == 0) & (first * 2 >= used - RING):
                    buf = TAIL + (r * RING + 2 * first - (used - RING)) * (2 * D)
                    sw = pairs[:, None] * (4 * D) + col[None, :]
                    tl.store(buf + sw, k0)
                    tl.store(buf + sw + D, s0)
                    tl.store(buf + sw + 2 * D, k1)
                    tl.store(buf + sw + 3 * D, s1)


@triton.jit(do_not_specialize=['requests', 'blocks'])
def _cache_update_kernel(K, S, C, M, TAIL, requests, blocks, chunks: tl.constexpr,
                         D: tl.constexpr, ROWS: tl.constexpr, RING: tl.constexpr, SINGLE: tl.constexpr,
                         PAIRS: tl.constexpr):
    col = tl.arange(0, D)
    end = tl.program_id(0) + 1 if SINGLE else requests * chunks
    step = 1 if SINGLE else tl.num_programs(0)
    for job in range(tl.program_id(0), end, step):
        r = job // chunks
        if TAIL is not None:
            # Prefetch a bounded tile independently of metadata. Only aligned,
            # complete pairs may consume it; the other cases reload K and S.
            flat = tl.arange(0, ROWS * 2 * D)
            source = (r * RING + (job % chunks) * ROWS) * (2 * D)
            staged = tl.load(TAIL + source + flat)
        block = tl.load(M + 4 * requests + r)
        used = tl.load(M + requests + r)
        start = tl.load(M + r)
        base = tl.load(M + 3 * requests + r).to(tl.int64)
        first = tl.maximum(0, used - RING) + (job % chunks) * ROWS
        if (block > 0) & (block < blocks) & (first < used):
            row = tl.arange(0, ROWS)
            src = row[:, None] * D + col[None, :]
            offset = (base + first) * D
            slot = (start + first) & (RING - 1)
            page = C + block.to(tl.int64) * (RING * 2 * D)
            ix = row[:, None] * (2 * D) + col[None, :]
            dst = page + slot * (2 * D)
            count = tl.minimum(ROWS, used - first)
            valid = (row < count)[:, None]
            if not SINGLE:
                k = tl.load(K + offset + src, valid, 0.0)
                s = tl.load(S + offset + src, valid, 0.0)
            packed: tl.constexpr = TAIL is not None
            ready = False
            if TAIL is not None:
                ready = (start % 2 == 0) & (used >= RING) & (used % (2 * PAIRS) == 0) & (slot + ROWS <= RING)
                if ready:
                    tl.store(dst + flat, staged)
            if packed and ready:
                pass
            elif SINGLE and (slot + ROWS <= RING) & (first + ROWS <= used):
                k = tl.load(K + offset + src)
                s = tl.load(S + offset + src)
                tl.store(dst + ix, k)
                tl.store(dst + D + ix, s)
            else:
                # Split a wrapped transfer into two contiguous segments.
                if SINGLE:
                    k = tl.load(K + offset + src, valid, 0.0)
                    s = tl.load(S + offset + src, valid, 0.0)
                before = tl.minimum(RING - slot, count)
                mask = (row < before)[:, None]
                tl.store(dst + ix, k, mask)
                tl.store(dst + D + ix, s, mask)
                if before < count:
                    wrap = (row >= before)[:, None] & valid
                    tl.store(dst - RING * (2 * D) + ix, k, wrap)
                    tl.store(dst - RING * (2 * D) + D + ix, s, wrap)


def compressor_from_projected_fwd(kv, scores, state_cache, metadata, out, max_query_len, num_cores,
                                  prev_rows, prev_row_indices):
    out.zero_()
    tokens, width = kv.shape
    requests = metadata.shape[1]
    if not tokens or not requests or not max_query_len:
        return out
    blocks = state_cache.shape[0]
    gathered = prev_rows is not None
    pairs = min(4096 // width, triton.next_power_of_2(max(1, max_query_len // 2)))
    chunks = triton.cdiv(max_query_len, 2 * pairs)
    # Stage complete pairs only when the input working set exceeds L2.
    packed = None
    if (not gathered and tokens * width * 8 > 128 * 1024**2 and max_query_len >= STATE_RING_ROWS
            and 2 * pairs <= STATE_RING_ROWS and requests * 4 <= num_cores):
        packed = kv.new_empty((requests, STATE_RING_ROWS, 2 * width))
    _pool_kernel[(min(requests * chunks, num_cores),)](
        kv, scores, state_cache, metadata, out, prev_rows, prev_row_indices, packed,
        requests, blocks, chunks, width, pairs, STATE_RING_ROWS, gathered,
    )
    # Separate launches guarantee all history reads precede any ring overwrite.
    if not gathered:
        tail = min(max_query_len, STATE_RING_ROWS)
        rows = min((8192 if requests > num_cores else 16384) // width,
                   triton.next_power_of_2(max(2, triton.cdiv(requests * tail, num_cores))),
                   triton.next_power_of_2(tail))
        chunks = triton.cdiv(tail, rows)
        _cache_update_kernel[(min(requests * chunks, num_cores),)](
            kv, scores, state_cache, metadata, packed, requests, blocks, chunks, width, rows, STATE_RING_ROWS,
            requests * chunks <= num_cores, pairs, multibuffer=requests * chunks > num_cores,
        )
    return out
