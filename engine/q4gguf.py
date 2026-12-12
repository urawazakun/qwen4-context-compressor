"""GGUF access and dequantization for the Qwen4-35B-A3B (qwen4exp) trainer.

- GGUFModel: every tensor of a split GGUF by name -> (dims, ggml type, file, absolute offset, bytes); raw bytes via memmap.
- torch dequantizers for the expert types (IQ2_XXS, IQ2_XS) and IQ4_NL (PLE table rows), so the quantized experts stay
  on the GPU in their GGUF bytes and are expanded per layer when used.
- dense tensors (Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL/BF16/F16/F32) are expanded once on the CPU with gguf-py's numpy code.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TYPE_SIZE = {0: (1, 4), 1: (1, 2), 8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
             14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
             22: (256, 82), 23: (256, 136), 29: (256, 56), 30: (1, 2)}
_SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


def _nbytes(dims, ty):
    blk, bs = TYPE_SIZE[ty]
    n = int(np.prod(dims))
    return n // blk * bs


class _R:
    def __init__(self, f):
        self.f = f

    def u(self, fmt):
        return struct.unpack('<' + fmt, self.f.read(struct.calcsize('<' + fmt)))[0]

    def s(self):
        return self.f.read(self.u('Q')).decode('utf-8')

    def val(self, t):
        if t in _SCALAR:
            return self.u(_SCALAR[t])
        if t == 8:
            return self.s()
        if t == 9:
            it = self.u('I'); n = self.u('Q')
            return [self.val(it) for _ in range(n)]
        raise ValueError(t)


class GGUFModel:
    def __init__(self, first_shard: str | Path, extra: list[str | Path] | None = None):
        """first_shard: a split model's shard 1 (its siblings are found) or a single file; extra: more files whose
        tensors join the table (e.g. the PLE shard beside a trunk view)"""
        first = Path(first_shard)
        name = first.name
        if '-00001-of-' in name:
            stem, rest = name.split('-00001-of-')
            n = int(rest[:5])
            paths = [first.with_name(f'{stem}-{i:05d}-of-{n:05d}.gguf') for i in range(1, n + 1)]
        else:
            paths = [first]
        paths += [Path(p) for p in (extra or [])]
        self.meta: dict = {}
        self.tensors: dict[str, tuple] = {}
        self._mm: dict[Path, np.memmap] = {}
        for p in paths:
            with open(p, 'rb') as f:
                r = _R(f)
                assert f.read(4) == b'GGUF'
                r.u('I'); nt = r.u('Q'); nkv = r.u('Q')
                align = 32
                for _ in range(nkv):
                    k = r.s(); t = r.u('I'); v = r.val(t)
                    self.meta.setdefault(k, v)
                    if k == 'general.alignment':
                        align = v
                infos = []
                for _ in range(nt):
                    tn = r.s(); nd = r.u('I'); dims = [r.u('Q') for _ in range(nd)]; ty = r.u('I'); off = r.u('Q')
                    infos.append((tn, dims, ty, off))
                data0 = (f.tell() + align - 1) // align * align
            for tn, dims, ty, off in infos:
                self.tensors.setdefault(tn, (dims, ty, p, data0 + off, _nbytes(dims, ty)))
        self.arch = self.meta['general.architecture']

    def hp(self, key, default=None):
        return self.meta.get(f'{self.arch}.{key}', default)

    def raw(self, name: str) -> np.ndarray:
        dims, ty, p, off, nb = self.tensors[name]
        if p not in self._mm:
            self._mm[p] = np.memmap(p, dtype=np.uint8, mode='r')
        return self._mm[p][off:off + nb]

    def raw_rows(self, name: str, rows: np.ndarray) -> np.ndarray:
        """bytes of the given rows (ne1 index) of a 2-D tensor: [len(rows), row_bytes]"""
        dims, ty, p, off, nb = self.tensors[name]
        row_bytes = _nbytes([dims[0]], ty)
        mm = self.raw(name)
        return mm.reshape(-1, row_bytes)[rows]

    def dense(self, name: str, dtype=torch.float32) -> torch.Tensor:
        """the whole tensor expanded on the CPU, torch layout [ne1, ne0] (rows x cols) or [ne0] for 1-D"""
        from gguf import quants, GGMLQuantizationType
        dims, ty, p, off, nb = self.tensors[name]
        raw = np.asarray(self.raw(name))
        if ty == 0:
            arr = raw.view(np.float32)
        elif ty == 1:
            arr = raw.view(np.float16).astype(np.float32)
        elif ty == 30:
            arr = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            arr = quants.dequantize(raw, GGMLQuantizationType(ty))
        arr = np.asarray(arr, dtype=np.float32).reshape(list(reversed(dims)))
        return torch.from_numpy(arr.copy()).to(dtype)


# ----------------------------------------------------------------------------------------------- torch dequantizers

class _Tables:
    cache: dict = {}

    @classmethod
    def get(cls, device):
        key = str(device)
        if key not in cls.cache:
            from gguf import quants
            for q in (quants.IQ2_XXS, quants.IQ2_XS, quants.IQ2_S, quants.IQ3_XXS):
                q.init_grid()
            t = {
                'ksigns': torch.tensor(np.frombuffer(quants.IQ2_XXS.ksigns, dtype=np.uint8).astype(np.int64), device=device),
                'xxs_grid': torch.tensor(quants.IQ2_XXS.grid.reshape(256, 8), dtype=torch.float32, device=device),
                'xs_grid': torch.tensor(quants.IQ2_XS.grid.reshape(512, 8), dtype=torch.float32, device=device),
                's_grid': torch.tensor(quants.IQ2_S.grid.reshape(1024, 8), dtype=torch.float32, device=device),
                'q3xxs_grid': torch.tensor(quants.IQ3_XXS.grid.reshape(256, 4), dtype=torch.float32, device=device),
                'iq4nl': torch.tensor([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
                                      dtype=torch.float32, device=device),
                'bits': torch.arange(8, device=device),
            }
            bits_u8 = torch.arange(8, device=device, dtype=torch.int64)
            ks_lut = 1.0 - 2.0 * ((t['ksigns'].unsqueeze(-1) >> bits_u8) & 1).float()
            t['ksigns_lut_f32'] = ks_lut.contiguous()
            t['ksigns_lut_f16'] = ks_lut.half().contiguous()
            t['xxs_grid_f16'] = t['xxs_grid'].half().contiguous()
            cls.cache[key] = t
        return cls.cache[key]


def _signs(idx7: torch.Tensor, tb) -> torch.Tensor:
    """7-bit sign indices -> [..., 8] of +-1 (precomputed LUT, avoids int64 bit-expansion)"""
    return F.embedding(idx7, tb['ksigns_lut_f32'])


_ALL_IQ_SRC = r"""
#include <cuda_fp16.h>
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;

extern "C" __global__ __launch_bounds__(256, 8)
void dq_iq2_xxs_f16(
    const uint8_t* __restrict__ blocks,
    const __half* __restrict__ xxs_grid,
    const uint8_t* __restrict__ ksigns,
    __half* __restrict__ out,
    const int nb
) {
    __shared__ __half s_grid[256 * 8];
    __shared__ uint8_t s_ksigns[128];
    const int tid = threadIdx.x;
    for (int i = tid; i < 2048; i += 256) s_grid[i] = xxs_grid[i];
    if (tid < 128) s_ksigns[tid] = ksigns[tid];
    __syncthreads();

    const int warp_in_cta = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int l = lane & 3;
    const int stride = gridDim.x * 8;

    for (int blk = blockIdx.x * 8 + warp_in_cta; blk < nb; blk += stride) {
        const uint8_t* b = blocks + (size_t)blk * 66;
        const float d_f = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(b)));
        const uint8_t* grp = b + 2 + g * 8;
        const uint16_t lo = *reinterpret_cast<const uint16_t*>(grp + 4);
        const uint16_t hi = *reinterpret_cast<const uint16_t*>(grp + 6);
        const uint32_t aux1 = (uint32_t)lo | ((uint32_t)hi << 16);
        const float db = d_f * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        const uint32_t idx = (uint32_t)grp[l];
        const uint32_t sidx = (aux1 >> (7 * l)) & 127u;
        const uint8_t sbits = s_ksigns[sidx];
        const __half* gv = s_grid + idx * 8;
        __half vals[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = db * __half2float(gv[j]);
            if ((sbits >> j) & 1u) v = -v;
            vals[j] = __float2half(v);
        }
        *reinterpret_cast<uint4*>(out + ((size_t)blk * 256 + (size_t)lane * 8)) = *reinterpret_cast<const uint4*>(vals);
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void dq_iq2_xs_f16(
    const uint8_t* __restrict__ blocks,
    const __half* __restrict__ xs_grid,
    const uint8_t* __restrict__ ksigns,
    __half* __restrict__ out,
    const int nb
) {
    __shared__ __half s_grid[512 * 8];
    __shared__ uint8_t s_ksigns[128];
    const int tid = threadIdx.x;
    for (int i = tid; i < 4096; i += 256) s_grid[i] = xs_grid[i];
    if (tid < 128) s_ksigns[tid] = ksigns[tid];
    __syncthreads();

    const int warp_in_cta = tid >> 5;
    const int lane = tid & 31;
    const int sub16 = lane >> 1;
    const int sc_off = 66 + (sub16 >> 1);
    const int sc_hi = sub16 & 1;
    const int stride = gridDim.x * 8;

    for (int blk = blockIdx.x * 8 + warp_in_cta; blk < nb; blk += stride) {
        const uint8_t* b = blocks + (size_t)blk * 74;
        const float d_f = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(b)));
        const uint16_t q = *reinterpret_cast<const uint16_t*>(b + 2 + lane * 2);
        const uint32_t gidx = (uint32_t)(q & 511u);
        const uint32_t sidx = (uint32_t)((q >> 9) & 127u);
        const uint8_t sc_b = b[sc_off];
        const uint32_t sc = sc_hi ? (sc_b >> 4) : (sc_b & 0x0Fu);
        const float db = d_f * (0.5f + (float)sc) * 0.25f;
        const uint8_t sbits = s_ksigns[sidx];
        const __half* gv = s_grid + gidx * 8;
        __half vals[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = db * __half2float(gv[j]);
            if ((sbits >> j) & 1u) v = -v;
            vals[j] = __float2half(v);
        }
        *reinterpret_cast<uint4*>(out + ((size_t)blk * 256 + (size_t)lane * 8)) = *reinterpret_cast<const uint4*>(vals);
    }
}

extern "C" __global__ __launch_bounds__(256, 3)
void dq_iq2_s_f16(
    const uint8_t* __restrict__ blocks,
    const __half* __restrict__ s_grid_in,
    __half* __restrict__ out,
    const int nb
) {
    __shared__ __half s_grid[1024 * 8];
    const int tid = threadIdx.x;
    for (int i = tid; i < 8192; i += 256) s_grid[i] = s_grid_in[i];
    __syncthreads();

    const int warp_in_cta = tid >> 5;
    const int lane = tid & 31;
    const int sub16 = lane >> 1;
    const int sc_off = 74 + (sub16 >> 1);
    const int sc_hi = sub16 & 1;
    const int qh_off = 66 + (lane >> 2);
    const int qh_sh = (lane & 3) * 2;
    const int stride = gridDim.x * 8;

    for (int blk = blockIdx.x * 8 + warp_in_cta; blk < nb; blk += stride) {
        const uint8_t* b = blocks + (size_t)blk * 82;
        const float d_f = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(b)));
        const uint32_t q_lo = (uint32_t)b[2 + lane];
        const uint8_t sbits = b[34 + lane];
        const uint32_t q_hi = ((uint32_t)b[qh_off] >> qh_sh) & 3u;
        const uint32_t gidx = q_lo | (q_hi << 8);
        const uint8_t sc_b = b[sc_off];
        const uint32_t sc = sc_hi ? (sc_b >> 4) : (sc_b & 0x0Fu);
        const float db = d_f * (0.5f + (float)sc) * 0.25f;
        const __half* gv = s_grid + gidx * 8;
        __half vals[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = db * __half2float(gv[j]);
            if ((sbits >> j) & 1u) v = -v;
            vals[j] = __float2half(v);
        }
        *reinterpret_cast<uint4*>(out + ((size_t)blk * 256 + (size_t)lane * 8)) = *reinterpret_cast<const uint4*>(vals);
    }
}

extern "C" __global__ __launch_bounds__(256, 8)
void dq_iq3_xxs_f16(
    const uint8_t* __restrict__ blocks,
    const __half* __restrict__ q3_grid,
    const uint8_t* __restrict__ ksigns,
    __half* __restrict__ out,
    const int nb
) {
    __shared__ __half s_grid[256 * 4];
    __shared__ uint8_t s_ksigns[128];
    const int tid = threadIdx.x;
    for (int i = tid; i < 1024; i += 256) s_grid[i] = q3_grid[i];
    if (tid < 128) s_ksigns[tid] = ksigns[tid];
    __syncthreads();

    const int warp_in_cta = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int l = lane & 3;
    const int stride = gridDim.x * 8;

    for (int blk = blockIdx.x * 8 + warp_in_cta; blk < nb; blk += stride) {
        const uint8_t* b = blocks + (size_t)blk * 98;
        const float d_f = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(b)));
        const uint16_t lo = *reinterpret_cast<const uint16_t*>(b + 66 + g * 4);
        const uint16_t hi = *reinterpret_cast<const uint16_t*>(b + 68 + g * 4);
        const uint32_t aux = (uint32_t)lo | ((uint32_t)hi << 16);
        const float db = d_f * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint32_t sidx = (aux >> (7 * l)) & 127u;
        const uint8_t sbits = s_ksigns[sidx];
        const __half* g0 = s_grid + (uint32_t)b[2 + lane * 2] * 4;
        const __half* g1 = s_grid + (uint32_t)b[2 + lane * 2 + 1] * 4;
        __half vals[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v0 = db * __half2float(g0[j]);
            if ((sbits >> j) & 1u) v0 = -v0;
            vals[j] = __float2half(v0);
            float v1 = db * __half2float(g1[j]);
            if ((sbits >> (j + 4)) & 1u) v1 = -v1;
            vals[j + 4] = __float2half(v1);
        }
        *reinterpret_cast<uint4*>(out + ((size_t)blk * 256 + (size_t)lane * 8)) = *reinterpret_cast<const uint4*>(vals);
    }
}
"""

_CUPY_MOD = None
_CUPY_KERNS = None
_CUPY_TRIED = False
_CUPY_STREAMS = {}

def _get_iq_cupy_kerns():
    global _CUPY_MOD, _CUPY_KERNS, _CUPY_TRIED
    if not _CUPY_TRIED:
        _CUPY_TRIED = True
        try:
            import cupy as cp
            _CUPY_MOD = cp.RawModule(code=_ALL_IQ_SRC)
            _CUPY_KERNS = {
                16: _CUPY_MOD.get_function("dq_iq2_xxs_f16"),
                17: _CUPY_MOD.get_function("dq_iq2_xs_f16"),
                22: _CUPY_MOD.get_function("dq_iq2_s_f16"),
                18: _CUPY_MOD.get_function("dq_iq3_xxs_f16"),
            }
        except Exception:
            _CUPY_KERNS = None
    return _CUPY_KERNS


def _ensure_cupy_tables(tb):
    if 'ksigns_u8' not in tb:
        tb['ksigns_u8'] = tb['ksigns'].to(torch.uint8).contiguous()
        tb['xs_grid_f16'] = tb['xs_grid'].half().contiguous()
        tb['s_grid_f16'] = tb['s_grid'].half().contiguous()
        tb['q3xxs_grid_f16'] = tb['q3xxs_grid'].half().contiguous()


def _run_cupy_iq(ty: int, blocks: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor | None:
    dev = blocks.device
    if dev.type != "cuda":
        return None
    kerns = _get_iq_cupy_kerns()
    if kerns is None or ty not in kerns:
        return None
    import cupy as cp
    tb = _Tables.get(dev)
    _ensure_cupy_tables(tb)
    if not blocks.is_contiguous():
        blocks = blocks.contiguous()
    nb = blocks.shape[0]
    out = torch.empty((nb, 256), dtype=torch.float16, device=dev)
    grid_x = min(640, (nb + 7) // 8)
    if grid_x > 0:
        s_ptr = torch.cuda.current_stream(dev).cuda_stream
        s_key = (dev.index, s_ptr)
        stream = _CUPY_STREAMS.get(s_key)
        if stream is None:
            stream = cp.cuda.ExternalStream(s_ptr)
            _CUPY_STREAMS[s_key] = stream
        with cp.cuda.Device(dev.index), stream:
            if ty == 16:
                kerns[16]((grid_x,), (256,), (blocks.data_ptr(), tb['xxs_grid_f16'].data_ptr(), tb['ksigns_u8'].data_ptr(), out.data_ptr(), nb))
            elif ty == 17:
                kerns[17]((grid_x,), (256,), (blocks.data_ptr(), tb['xs_grid_f16'].data_ptr(), tb['ksigns_u8'].data_ptr(), out.data_ptr(), nb))
            elif ty == 22:
                kerns[22]((grid_x,), (256,), (blocks.data_ptr(), tb['s_grid_f16'].data_ptr(), out.data_ptr(), nb))
            elif ty == 18:
                kerns[18]((grid_x,), (256,), (blocks.data_ptr(), tb['q3xxs_grid_f16'].data_ptr(), tb['ksigns_u8'].data_ptr(), out.data_ptr(), nb))
    return out if out_dtype == torch.float16 else out.to(out_dtype)


def dq_iq2_xxs(blocks: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    res = _run_cupy_iq(16, blocks, out_dtype)
    if res is not None:
        return res
    tb = _Tables.get(blocks.device)
    nb = blocks.shape[0]
    d = blocks[:, :2].contiguous().view(torch.float16).reshape(nb, 1)
    q = blocks[:, 2:].reshape(nb, 8, 8)
    idx = q[:, :, :4].to(torch.int32)
    aux1 = q[:, :, 4:].contiguous().view(torch.int32).reshape(nb, 8)
    db = (d.float() * (0.5 + ((aux1 >> 28) & 15).float()) * 0.25).half()
    sidx = torch.stack([(aux1 >> (7 * l)) & 127 for l in range(4)], dim=-1)
    out = (db.reshape(nb, 8, 1, 1) * F.embedding(idx, tb['xxs_grid_f16']) * F.embedding(sidx, tb['ksigns_lut_f16'])).reshape(nb, 256)
    return out if out_dtype == torch.float16 else out.to(out_dtype)


def dq_iq2_xs(blocks: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    res = _run_cupy_iq(17, blocks, out_dtype)
    if res is not None:
        return res
    tb = _Tables.get(blocks.device)
    nb = blocks.shape[0]
    d = blocks[:, :2].contiguous().view(torch.float16).float().reshape(nb, 1)
    qs = blocks[:, 2:66].contiguous().view(torch.int16).long() & 0xFFFF
    sc = blocks[:, 66:74].long()
    scales = torch.stack([sc & 0x0F, sc >> 4], dim=-1).reshape(nb, 16).float()
    db = d * (0.5 + scales) * 0.25
    out = (db.reshape(nb, 16, 1, 1) * (tb['xs_grid'][qs & 511] * _signs(qs >> 9, tb)).reshape(nb, 16, 2, 8)).reshape(nb, 256)
    return out if out_dtype == torch.float32 else out.to(out_dtype)


def dq_iq2_s(blocks: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    res = _run_cupy_iq(22, blocks, out_dtype)
    if res is not None:
        return res
    tb = _Tables.get(blocks.device)
    nb = blocks.shape[0]
    d = blocks[:, :2].contiguous().view(torch.float16).float().reshape(nb, 1)
    qs, sg, qh, sc = blocks[:, 2:34].long(), blocks[:, 34:66].long(), blocks[:, 66:74].long(), blocks[:, 74:82].long()
    scales = torch.stack([sc & 0x0F, sc >> 4], dim=-1).reshape(nb, 16).float()
    db = d * (0.5 + scales) * 0.25
    signs = 1.0 - 2.0 * ((sg.unsqueeze(-1) >> tb['bits']) & 1).float()
    hi = torch.stack([(qh >> s) & 3 for s in (0, 2, 4, 6)], dim=-1).reshape(nb, 32)
    out = (db.reshape(nb, 16, 1, 1) * (tb['s_grid'][qs | (hi << 8)] * signs).reshape(nb, 16, 2, 8)).reshape(nb, 256)
    return out if out_dtype == torch.float32 else out.to(out_dtype)


def dq_iq3_xxs(blocks: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    res = _run_cupy_iq(18, blocks, out_dtype)
    if res is not None:
        return res
    tb = _Tables.get(blocks.device)
    nb = blocks.shape[0]
    d = blocks[:, :2].contiguous().view(torch.float16).float().reshape(nb, 1)
    qs = blocks[:, 2:66].long()
    aux = blocks[:, 66:98].contiguous().view(torch.int32).reshape(nb, 8).long() & 0xFFFFFFFF
    db = d * (0.5 + (aux >> 28).float()) * 0.5
    sidx = torch.stack([(aux >> (7 * l)) & 127 for l in range(4)], dim=-1)
    out = (db.reshape(nb, 8, 1, 1) * tb['q3xxs_grid'][qs].reshape(nb, 8, 4, 8) * _signs(sidx, tb)).reshape(nb, 256)
    return out if out_dtype == torch.float32 else out.to(out_dtype)


def dq_iq4_nl(blocks: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    tb = _Tables.get(blocks.device)
    nb = blocks.shape[0]
    d = blocks[:, :2].contiguous().view(torch.float16).float().reshape(nb, 1)
    q = blocks[:, 2:].long()
    vals = torch.cat([tb['iq4nl'][q & 0x0F], tb['iq4nl'][q >> 4]], dim=-1)
    out = d * vals
    return out if out_dtype == torch.float32 else out.to(out_dtype)


DQ = {16: (dq_iq2_xxs, 66, 256), 17: (dq_iq2_xs, 74, 256), 18: (dq_iq3_xxs, 98, 256), 22: (dq_iq2_s, 82, 256),
      20: (dq_iq4_nl, 18, 32)}


def dequant_rows(raw: torch.Tensor, ty: int, n_cols: int, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """raw [n_rows, row_bytes] uint8 of one of the DQ types -> [n_rows, n_cols] out_dtype"""
    fn, bs, blk = DQ[ty]
    n_rows = raw.shape[0]
    out = fn(raw.reshape(-1, bs), out_dtype=out_dtype)
    return out.reshape(n_rows, n_cols)
