"""Zero-SDK NVRTC CUDA (`sm_89`) backend for Cone-RaBitQ v3.0.0 Golay/Leech FastScan.

Loads `nvrtc64_130_0.dll` + `nvcuda.dll` dynamically (no CUDA Toolkit or PyTorch required)
and compiles `cuda/cone_golay_sm89.cu` directly into a native CUBIN.
"""

from __future__ import annotations

import ctypes
import os
import pathlib
import sys
from typing import Any

import numpy as np
import numpy.typing as npt

_G8_SYS_ROWS = np.array(
    [0xBBF801, 0x7DD902, 0x8A5A04, 0x891708, 0x615510, 0x5FBC20, 0x0BB240, 0x0FC880],
    dtype=np.uint32,
)
_G24_SYS_ROWS = np.array(
    [
        0x45F001, 0x1E7002, 0xD2B004, 0x793008, 0x379010, 0x6AD020,
        0xAD5040, 0x9DA080, 0xA6E100, 0xCB6200, 0xF1C400, 0xFE0800,
    ],
    dtype=np.uint32,
)


def build_g24_parity_table() -> npt.NDArray[np.uint16]:
    """Return 4096-entry uint16 systematic G24 parity table `p = P^T m`."""
    m = np.arange(4096, dtype=np.uint32)
    cw = np.zeros(4096, dtype=np.uint32)
    for r in range(12):
        cw ^= np.where((m >> r) & 1, _G24_SYS_ROWS[r], np.uint32(0))
    return ((cw >> 12) & 0xFFF).astype(np.uint16)


def build_g8_codewords() -> npt.NDArray[np.uint32]:
    """Return 256-entry uint32 systematic [24, 8, 8] codeword bitmasks."""
    m = np.arange(256, dtype=np.uint32)
    cw = np.zeros(256, dtype=np.uint32)
    for r in range(8):
        cw ^= np.where((m >> r) & 1, _G8_SYS_ROWS[r], np.uint32(0))
    return cw


def build_gpu_nibble_lut_f16(
    q_rot: npt.NDArray[np.float32], n_blk24_pad8: int
) -> npt.NDArray[np.uint16]:
    """Build `(6 * n_blk24_pad8, 16)` float16 nibble LUT stored as raw uint16 bits."""
    d_pad = n_blk24_pad8 * 24
    q = np.zeros(d_pad, dtype=np.float32)
    n_copy = min(len(q_rot), d_pad)
    q[:n_copy] = q_rot[:n_copy]
    q4 = q.reshape(n_blk24_pad8 * 6, 4)
    nibs = np.arange(16, dtype=np.uint32)
    signs = np.where((nibs[:, None] >> np.arange(4, dtype=np.uint32)[None, :]) & 1, -1.0, 1.0).astype(
        np.float32
    )
    lut_f32 = q4 @ signs.T
    return lut_f32.astype(np.float16).view(np.uint16).reshape(-1)


def build_gpu_g8_lut_f16(
    q_rot: npt.NDArray[np.float32], n_blk24_pad4: int
) -> npt.NDArray[np.uint16]:
    """Build `(n_blk24_pad4, 256)` direct float16 block LUT for Golay [24, 8, 8]."""
    d_pad = n_blk24_pad4 * 24
    q = np.zeros(d_pad, dtype=np.float32)
    n_copy = min(len(q_rot), d_pad)
    q[:n_copy] = q_rot[:n_copy]
    q24 = q.reshape(n_blk24_pad4, 24)
    cw = build_g8_codewords()
    signs = np.where((cw[:, None] >> np.arange(24, dtype=np.uint32)[None, :]) & 1, -1.0, 1.0).astype(
        np.float32
    )
    lut_f32 = q24 @ signs.T
    return lut_f32.astype(np.float16).view(np.uint16).reshape(-1)


def build_gpu_spike_lut_f16(
    q_rot: npt.NDArray[np.float32], n_blk24_pad8: int
) -> npt.NDArray[np.uint16]:
    """Build `(n_blk24_pad8, 64)` float16 Leech Shape-3 spike LUT."""
    d_pad = n_blk24_pad8 * 24
    q = np.zeros(d_pad, dtype=np.float32)
    n_copy = min(len(q_rot), d_pad)
    q[:n_copy] = q_rot[:n_copy]
    q24 = q.reshape(n_blk24_pad8, 24)
    out = np.zeros((n_blk24_pad8, 64), dtype=np.float32)
    out[:, :24] = -4.0 * q24
    out[:, 32:56] = +4.0 * q24
    return out.astype(np.float16).view(np.uint16).reshape(-1)


def pack_g24_messages_to_gpu_soa(msgs_u16: npt.NDArray[np.uint16]) -> npt.NDArray[np.uint32]:
    """Pack `(N, n_blk24)` 12-bit Golay messages into SoA `(3 * n_groups8, N)` uint32."""
    n, n_blk = msgs_u16.shape
    n_groups8 = (n_blk + 7) // 8
    pad_blk = n_groups8 * 8
    m = np.zeros((n, pad_blk), dtype=np.uint32)
    m[:, :n_blk] = msgs_u16.astype(np.uint32) & 0xFFF
    out = np.zeros((3 * n_groups8, n), dtype=np.uint32)
    for g in range(n_groups8):
        b = 8 * g
        m0, m1, m2, m3 = m[:, b], m[:, b + 1], m[:, b + 2], m[:, b + 3]
        m4, m5, m6, m7 = m[:, b + 4], m[:, b + 5], m[:, b + 6], m[:, b + 7]
        out[3 * g + 0] = m0 | (m1 << 12) | ((m2 & 0xFF) << 24)
        out[3 * g + 1] = (m2 >> 8) | (m3 << 4) | (m4 << 16) | ((m5 & 0xF) << 28)
        out[3 * g + 2] = (m5 >> 4) | (m6 << 8) | (m7 << 20)
    return np.ascontiguousarray(out)


def pack_g8_codes_to_gpu_soa(codes_u8: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint32]:
    """Pack `(N, n_blk24)` 8-bit G8 codes into SoA `(n_blk24_pad4 // 4, N)` uint32."""
    n, n_blk = codes_u8.shape
    n_words = (n_blk + 3) // 4
    c = np.zeros((n, n_words * 4), dtype=np.uint32)
    c[:, :n_blk] = codes_u8.astype(np.uint32)
    out = np.zeros((n_words, n), dtype=np.uint32)
    for w in range(n_words):
        out[w] = (
            c[:, 4 * w]
            | (c[:, 4 * w + 1] << 8)
            | (c[:, 4 * w + 2] << 16)
            | (c[:, 4 * w + 3] << 24)
        )
    return np.ascontiguousarray(out)


def pack_spikes_to_gpu_soa(spikes_u8: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint32]:
    """Pack `(N, n_blk24)` 6-bit spikes into SoA `(3 * n_groups16, N)` uint32."""
    n, n_blk = spikes_u8.shape
    n_groups16 = (n_blk + 15) // 16
    s = np.zeros((n, n_groups16 * 16), dtype=np.uint32)
    s[:, :n_blk] = spikes_u8.astype(np.uint32) & 0x3F
    out = np.zeros((3 * n_groups16, n), dtype=np.uint32)
    for q in range(n_groups16):
        b = 16 * q
        out[3 * q + 0] = (
            s[:, b + 0]
            | (s[:, b + 1] << 6)
            | (s[:, b + 2] << 12)
            | (s[:, b + 3] << 18)
            | (s[:, b + 4] << 24)
            | ((s[:, b + 5] & 0x3) << 30)
        )
        out[3 * q + 1] = (
            (s[:, b + 5] >> 2)
            | (s[:, b + 6] << 4)
            | (s[:, b + 7] << 10)
            | (s[:, b + 8] << 16)
            | (s[:, b + 9] << 22)
            | ((s[:, b + 10] & 0xF) << 28)
        )
        out[3 * q + 2] = (
            (s[:, b + 10] >> 4)
            | (s[:, b + 11] << 2)
            | (s[:, b + 12] << 8)
            | (s[:, b + 13] << 14)
            | (s[:, b + 14] << 20)
            | (s[:, b + 15] << 26)
        )
    return np.ascontiguousarray(out)


def unpack_stripe64_g24_to_messages(
    codes_stripe: npt.NDArray[np.uint8], n: int, n_blk24_pad: int
) -> npt.NDArray[np.uint16]:
    """Unpack CPU 64-vector striped G24 slab into `(N, n_blk24_pad)` 12-bit messages."""
    n_pairs = n_blk24_pad // 2
    n_grps = (n + 63) // 64
    arr = codes_stripe[: n_grps * n_pairs * 3 * 64].reshape(n_grps, n_pairs, 3, 64)
    z0 = arr[:, :, 0, :].transpose(0, 2, 1).reshape(n_grps * 64, n_pairs)[:n].astype(np.uint16)
    z1 = arr[:, :, 1, :].transpose(0, 2, 1).reshape(n_grps * 64, n_pairs)[:n].astype(np.uint16)
    z2 = arr[:, :, 2, :].transpose(0, 2, 1).reshape(n_grps * 64, n_pairs)[:n].astype(np.uint16)
    out = np.empty((n, n_blk24_pad), dtype=np.uint16)
    out[:, 0::2] = z0 | ((z2 & 0x0F) << 8)
    out[:, 1::2] = z1 | ((z2 >> 4) << 8)
    return out


def unpack_stripe64_g8_to_codes(
    codes_stripe: npt.NDArray[np.uint8], n: int, n_blk24: int
) -> npt.NDArray[np.uint8]:
    """Unpack CPU 64-vector striped G8 slab into `(N, n_blk24)` uint8 codes."""
    n_grps = (n + 63) // 64
    arr = codes_stripe[: n_grps * n_blk24 * 64].reshape(n_grps, n_blk24, 64)
    return np.ascontiguousarray(arr.transpose(0, 2, 1).reshape(n_grps * 64, n_blk24)[:n])


def unpack_stripe64_leech_to_msgs_and_spikes(
    codes_stripe: npt.NDArray[np.uint8], n: int, n_blk24_pad: int
) -> tuple[npt.NDArray[np.uint16], npt.NDArray[np.uint8]]:
    """Unpack CPU 64-vector striped LeechShape3 slab into `(msgs_u16, spikes_u8)`."""
    n_pairs = n_blk24_pad // 2
    n_quads = n_blk24_pad // 4
    g_bytes = n_pairs * 3 * 64
    k_bytes = n_quads * 3 * 64
    n_grps = (n + 63) // 64
    raw = codes_stripe[: n_grps * (g_bytes + k_bytes)].reshape(n_grps, g_bytes + k_bytes)
    g_part = np.ascontiguousarray(raw[:, :g_bytes]).reshape(-1)
    msgs = unpack_stripe64_g24_to_messages(g_part, n, n_blk24_pad)

    k_arr = raw[:, g_bytes:].reshape(n_grps, n_quads, 3, 64)
    kb0 = k_arr[:, :, 0, :].transpose(0, 2, 1).reshape(n_grps * 64, n_quads)[:n]
    kb1 = k_arr[:, :, 1, :].transpose(0, 2, 1).reshape(n_grps * 64, n_quads)[:n]
    kb2 = k_arr[:, :, 2, :].transpose(0, 2, 1).reshape(n_grps * 64, n_quads)[:n]
    spks = np.empty((n, n_blk24_pad), dtype=np.uint8)
    spks[:, 0::4] = kb0 & 0x3F
    spks[:, 1::4] = ((kb0 >> 6) | (kb1 << 2)) & 0x3F
    spks[:, 2::4] = ((kb1 >> 4) | (kb2 << 4)) & 0x3F
    spks[:, 3::4] = (kb2 >> 2) & 0x3F
    return msgs, spks


def pad_sex_lut_for_gpu(
    sex_lut_u8: npt.NDArray[np.uint8], n_groups8: int
) -> npt.NDArray[np.uint8]:
    """Zero-pad CPU `sex_lut` (`4*n_blk24_pad*64` B) to `n_groups8 * 2048` B for GPU SMEM load."""
    need = n_groups8 * 2048
    out = np.zeros(need, dtype=np.uint8)
    n_copy = min(int(sex_lut_u8.size), need)
    out[:n_copy] = sex_lut_u8.reshape(-1)[:n_copy]
    return np.ascontiguousarray(out)


def unpack_row_extra_g24_to_messages(
    codes_row_extra: npt.NDArray[np.uint8], n: int, n_blk24_pad: int, extra_layers: int
) -> list[npt.NDArray[np.uint16]]:
    """Unpack contiguous row-major progressive extra layers `[m2 || ...]` into per-layer `(N, n_blk24_pad)`."""
    n_pairs = n_blk24_pad // 2
    row_bytes = n_pairs * 3
    arr = codes_row_extra[: n * extra_layers * row_bytes].reshape(n, extra_layers, n_pairs, 3)
    layers: list[npt.NDArray[np.uint16]] = []
    for li in range(extra_layers):
        z0 = arr[:, li, :, 0].astype(np.uint16)
        z1 = arr[:, li, :, 1].astype(np.uint16)
        z2 = arr[:, li, :, 2].astype(np.uint16)
        out = np.empty((n, n_blk24_pad), dtype=np.uint16)
        out[:, 0::2] = z0 | ((z2 & 0x0F) << 8)
        out[:, 1::2] = z1 | ((z2 >> 4) << 8)
        layers.append(out)
    return layers


class CudaGolayEngine:
    """Zero-SDK NVRTC CUDA (`sm_89`) runner for Cone-RaBitQ Golay/Leech kernels."""

    def __init__(self, arch: str = "sm_89", cu_path: pathlib.Path | None = None) -> None:
        self._closed = True
        self._nvrtc: Any = None
        self._cuda: Any = None
        self._ctx = ctypes.c_void_p(0)
        self._mod = ctypes.c_void_p(0)
        self._funcs: dict[str, ctypes.c_void_p] = {}
        self.device_name = ""

        self._load_libraries()
        self._init_context()

        if cu_path is None:
            cu_path = pathlib.Path(__file__).resolve().parents[2] / "cuda" / "cone_golay_sm89.cu"
        source = cu_path.read_text(encoding="utf-8")
        cubin = self._compile_cubin(source, arch=arch)
        self._check_cu(self._cuda.cuModuleLoadData(ctypes.byref(self._mod), cubin), "cuModuleLoadData")
        for name in (
            "k_lop3_g24_parity_32x",
            "k_fp16_dense_scan",
            "k_rabitq_1b_scan",
            "k_cone_g8_033b_scan",
            "k_cone_g24_050b_scan",
            "k_cone_leech_075b_scan",
            "k_cone_2xgolay_100b_scan",
            "k_cone_progressive_stage1_compact",
            "k_cone_progressive_stage2_refine",
            "k_cone_g24_050b_sex_scan",
            "k_cone_2xgolay_100b_sex_scan",
            "k_cone_3xgolay_150b_sex_scan",
            "k_cone_4xgolay_200b_sex_scan",
            "k_cone_progressive_stage1_sex_compact",
            "k_cone_progressive_3xgolay_stage2_sex_refine",
            "k_cone_progressive_4xgolay_stage2_sex_refine",
            "k_exrabitq_2b_scan",
            "k_e8q_fs_1b_scan",
        ):
            fn = ctypes.c_void_p(0)
            self._check_cu(
                self._cuda.cuModuleGetFunction(ctypes.byref(fn), self._mod, name.encode("ascii")),
                f"cuModuleGetFunction({name})",
            )
            self._funcs[name] = fn
        self._closed = False

    def _load_libraries(self) -> None:
        if sys.platform == "win32":
            local_app = os.environ.get("LOCALAPPDATA", "")
            cand_dirs = [
                pathlib.Path(local_app) / "Programs" / "Ollama" / "lib" / "ollama" / "cuda_v13",
                pathlib.Path(local_app) / "Programs" / "Ollama" / "lib" / "ollama" / "cuda_v12",
            ]
            nvrtc_dll = None
            for d in cand_dirs:
                if not d.exists():
                    continue
                for dll_name in ("nvrtc64_130_0.dll", "nvrtc64_120_0.dll"):
                    p = d / dll_name
                    if p.exists():
                        os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
                        ctypes.windll.kernel32.SetDllDirectoryA(str(d).encode("ascii"))
                        for bi in ("nvrtc-builtins64_130.dll", "nvrtc-builtins64_120.dll"):
                            bp = d / bi
                            if bp.exists():
                                ctypes.CDLL(str(bp))
                        nvrtc_dll = ctypes.CDLL(str(p))
                        break
                if nvrtc_dll is not None:
                    break
            if nvrtc_dll is None:
                nvrtc_dll = ctypes.CDLL("nvrtc64_130_0.dll")
            self._nvrtc = nvrtc_dll
            self._cuda = ctypes.CDLL("nvcuda.dll")
        else:
            self._nvrtc = ctypes.CDLL("libnvrtc.so")
            self._cuda = ctypes.CDLL("libcuda.so.1")

        # Declare Driver API signatures
        cu = self._cuda
        cu.cuInit.argtypes = [ctypes.c_uint]
        cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cu.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
        cu.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
        cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        cu.cuModuleUnload.argtypes = [ctypes.c_void_p]
        cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        cu.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
        cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        cu.cuMemsetD32_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint, ctypes.c_size_t]
        cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        cu.cuCtxSynchronize.argtypes = []
        cu.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        cu.cuEventDestroy_v2.argtypes = [ctypes.c_void_p]
        cu.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cu.cuEventSynchronize.argtypes = [ctypes.c_void_p]
        cu.cuEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]

    def _check_cu(self, rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA driver error {rc} in {op}")

    def _init_context(self) -> None:
        self._check_cu(self._cuda.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        self._check_cu(self._cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        name_buf = ctypes.create_string_buffer(256)
        self._check_cu(self._cuda.cuDeviceGetName(name_buf, 256, dev.value), "cuDeviceGetName")
        self.device_name = name_buf.value.decode("utf-8", errors="replace")
        self._check_cu(self._cuda.cuCtxCreate_v2(ctypes.byref(self._ctx), 0, dev.value), "cuCtxCreate_v2")

    def _compile_cubin(self, source: str, arch: str) -> bytes:
        nv = self._nvrtc
        nv.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        nv.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        nv.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nv.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        nv.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nv.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        nv.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

        prog = ctypes.c_void_p(0)
        rc = nv.nvrtcCreateProgram(
            ctypes.byref(prog), source.encode("utf-8"), b"cone_golay_sm89.cu", 0, None, None
        )
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed: rc={rc}")
        try:
            opts = (ctypes.c_char_p * 2)(
                f"--gpu-architecture={arch}".encode("ascii"),
                b"--use_fast_math",
            )
            rc = nv.nvrtcCompileProgram(prog, 2, opts)
            if rc != 0:
                log_sz = ctypes.c_size_t(0)
                nv.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
                nv.nvrtcGetProgramLog(prog, log_buf)
                raise RuntimeError(f"NVRTC compile failed (rc={rc}):\n{log_buf.value.decode()}")
            sz = ctypes.c_size_t(0)
            rc = nv.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
            if rc != 0:
                raise RuntimeError(f"nvrtcGetCUBINSize failed: rc={rc}")
            buf = ctypes.create_string_buffer(sz.value)
            rc = nv.nvrtcGetCUBIN(prog, buf)
            if rc != 0:
                raise RuntimeError(f"nvrtcGetCUBIN failed: rc={rc}")
            return buf.raw
        finally:
            nv.nvrtcDestroyProgram(ctypes.byref(prog))

    def alloc_upload(self, arr: npt.NDArray[Any]) -> int:
        c_arr = np.ascontiguousarray(arr)
        ptr = ctypes.c_uint64(0)
        nbytes = max(4, int(c_arr.nbytes))
        self._check_cu(self._cuda.cuMemAlloc_v2(ctypes.byref(ptr), nbytes), "cuMemAlloc")
        if c_arr.nbytes > 0:
            self._check_cu(
                self._cuda.cuMemcpyHtoD_v2(ptr.value, c_arr.ctypes.data, c_arr.nbytes),
                "cuMemcpyHtoD",
            )
        return int(ptr.value)

    def alloc_empty(self, nbytes: int) -> int:
        ptr = ctypes.c_uint64(0)
        self._check_cu(self._cuda.cuMemAlloc_v2(ctypes.byref(ptr), max(4, nbytes)), "cuMemAlloc")
        return int(ptr.value)

    def download(self, d_ptr: int, shape: tuple[int, ...], dtype: Any) -> npt.NDArray[Any]:
        out = np.empty(shape, dtype=dtype)
        if out.nbytes > 0:
            self._check_cu(
                self._cuda.cuMemcpyDtoH_v2(out.ctypes.data, d_ptr, out.nbytes),
                "cuMemcpyDtoH",
            )
        return out

    def free(self, d_ptr: int) -> None:
        if d_ptr:
            self._cuda.cuMemFree_v2(ctypes.c_uint64(d_ptr))

    def memset_u32(self, d_ptr: int, val: int, count: int) -> None:
        self._check_cu(self._cuda.cuMemsetD32_v2(ctypes.c_uint64(d_ptr), val, count), "cuMemsetD32")

    def launch(
        self,
        name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
    ) -> None:
        arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        self._check_cu(
            self._cuda.cuLaunchKernel(
                self._funcs[name],
                grid[0], grid[1], grid[2],
                block[0], block[1], block[2],
                0, None, arg_ptrs, None,
            ),
            f"cuLaunchKernel({name})",
        )

    def sync(self) -> None:
        self._check_cu(self._cuda.cuCtxSynchronize(), "cuCtxSynchronize")

    def get_kernel_attributes(self, name: str) -> dict[str, int]:
        """Query exact compiled CUBIN attributes (`local_bytes`, `shared_bytes`, `num_regs`)."""
        fn = self._funcs[name]
        # CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES=1, LOCAL_SIZE_BYTES=3, NUM_REGS=4
        out: dict[str, int] = {}
        for key, attr_id in (("shared_bytes", 1), ("local_bytes", 3), ("num_regs", 4)):
            val = ctypes.c_int(-1)
            self._check_cu(
                self._cuda.cuFuncGetAttribute(ctypes.byref(val), attr_id, fn),
                f"cuFuncGetAttribute({name}, {key})",
            )
            out[key] = int(val.value)
        return out

    def time_kernel_ms(self, fn_call: Any) -> float:
        ev0 = ctypes.c_void_p(0)
        ev1 = ctypes.c_void_p(0)
        self._check_cu(self._cuda.cuEventCreate(ctypes.byref(ev0), 0), "cuEventCreate")
        self._check_cu(self._cuda.cuEventCreate(ctypes.byref(ev1), 0), "cuEventCreate")
        try:
            self._check_cu(self._cuda.cuEventRecord(ev0, None), "cuEventRecord")
            fn_call()
            self._check_cu(self._cuda.cuEventRecord(ev1, None), "cuEventRecord")
            self._check_cu(self._cuda.cuEventSynchronize(ev1), "cuEventSynchronize")
            ms = ctypes.c_float(0.0)
            self._check_cu(self._cuda.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1), "cuEventElapsedTime")
            return float(ms.value)
        finally:
            self._cuda.cuEventDestroy_v2(ev0)
            self._cuda.cuEventDestroy_v2(ev1)

    def verify_lop3_parity_all_4096(self) -> int:
        """Exhaustively verify Z3-UNSAT 21-op inline PTX lop3.b32 parity SLP on all 4096 G24 inputs."""
        ref_par = build_g24_parity_table()
        n_blocks = 4096 // 32
        in_soa = np.zeros((12, n_blocks), dtype=np.uint32)
        for blk in range(n_blocks):
            for lane in range(32):
                m = blk * 32 + lane
                for bit in range(12):
                    if (m >> bit) & 1:
                        in_soa[bit, blk] |= np.uint32(1 << lane)
        d_in = self.alloc_upload(in_soa)
        d_out = self.alloc_empty(in_soa.nbytes)
        try:
            a_in = ctypes.c_uint64(d_in)
            a_out = ctypes.c_uint64(d_out)
            a_nb = ctypes.c_uint32(n_blocks)
            self.launch("k_lop3_g24_parity_32x", ((n_blocks + 127) // 128, 1, 1), (128, 1, 1), [a_in, a_out, a_nb])
            self.sync()
            out_soa = self.download(d_out, (12, n_blocks), np.uint32)
        finally:
            self.free(d_in)
            self.free(d_out)

        mismatches = 0
        for blk in range(n_blocks):
            for lane in range(32):
                m = blk * 32 + lane
                p = 0
                for bit in range(12):
                    if (int(out_soa[bit, blk]) >> lane) & 1:
                        p |= 1 << bit
                if p != int(ref_par[m]):
                    mismatches += 1
        return mismatches

    def close(self) -> None:
        if not self._closed:
            if self._mod.value:
                self._cuda.cuModuleUnload(self._mod)
                self._mod = ctypes.c_void_p(0)
            if self._ctx.value:
                self._cuda.cuCtxDestroy_v2(self._ctx)
                self._ctx = ctypes.c_void_p(0)
            self._closed = True

    def __enter__(self) -> CudaGolayEngine:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
