"""Reading .srs bundles without torch: zip + a minimal torch.save() reader, NVFP4 decode."""
import collections
import io
import json
import pickle
from types import SimpleNamespace
import zipfile

import numpy as np

SRS_FORMATS = ('srs-v3',)
_STORAGE_DTYPES = {'FloatStorage': np.float32, 'HalfStorage': np.float16, 'ByteStorage': np.uint8,
                   'LongStorage': np.int64, 'IntStorage': np.int32, 'BoolStorage': np.bool_,
                   'DoubleStorage': np.float64}


def read_pt(data):
    """torch.save() zip format with plain tensors -> numpy arrays."""
    archive = zipfile.ZipFile(io.BytesIO(data))
    pkl = next(n for n in archive.namelist() if n.endswith('/data.pkl'))
    root = pkl[:-len('data.pkl')]
    storages = {}

    def rebuild(storage, offset, size, stride, *_):
        return np.lib.stride_tricks.as_strided(
            storage[offset:], tuple(size), tuple(s * storage.itemsize for s in stride))

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'torch._utils' and name == '_rebuild_tensor_v2':
                return rebuild
            if module == 'torch' and name in _STORAGE_DTYPES:
                return np.dtype(_STORAGE_DTYPES[name])
            if module == 'collections' and name == 'OrderedDict':
                return collections.OrderedDict
            raise pickle.UnpicklingError(f'unsupported object in .pt: {module}.{name}')

        def persistent_load(self, pid):
            _, dtype, key, _, _ = pid
            if key not in storages:
                storages[key] = np.frombuffer(archive.read(f'{root}data/{key}'), dtype)
            return storages[key]

    return Unpickler(io.BytesIO(archive.read(pkl))).load()


def as_namespace(data):
    return json.loads(json.dumps(data), object_hook=lambda d: SimpleNamespace(**d))


def load_bundle(path):
    with zipfile.ZipFile(path) as bundle:
        meta = json.loads(bundle.read('meta.json'))
        if meta.get('format') not in SRS_FORMATS:
            raise ValueError(f'not a supported .srs bundle (format {meta.get("format")!r}); repack the checkpoint')
        config = json.loads(bundle.read('config.json'))
        state = read_pt(bundle.read('model.pt'))['state']
        tokenizer_json = bundle.read('tokenizer.json').decode('utf-8')
    return meta, config, state, tokenizer_json


# ---------------------------------------------------------------- NVFP4
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def _e4m3_table():
    table = np.empty(256, np.float32)
    for b in range(256):
        sign, e, m = -1. if b & 128 else 1., (b >> 3) & 15, b & 7
        table[b] = np.nan if e == 15 and m == 7 else sign * (m / 8 * 2. ** -6 if e == 0 else (1 + m / 8) * 2. ** (e - 7))
    return table


E4M3 = _e4m3_table()


def scale_table(fmt, amax):
    """lut[scale byte] = (block scale * amax) / (6 * scale_max), the factor of a 16-block (float32)."""
    ue5m3, scale_max = int(fmt[0]), int(fmt[1]) or (114688 if fmt[0] else 448)
    bytes_ = np.arange(256, dtype=np.uint32)
    sb = ((bytes_ << 20).view(np.float32) * np.float32(2. ** 112)) if ue5m3 else E4M3
    return (sb * np.float32(amax)) * (np.float32(1) / np.float32(6 * scale_max))


def dequantize_nvfp4(data, scales, amax, fmt, cols):
    """Decode packed NVFP4 like nvfp4effma. data uint8 [rows, cols/2] (column 2c in the low
    nibble), scales uint8 [rows, >= cols/16], amax float32 [1], fmt = [ue5m3, scale_max]."""
    rows = data.shape[0]
    codes = np.stack([data & 15, data >> 4], -1).reshape(rows, -1)[:, :cols]
    values = E2M1[codes].reshape(rows, cols // 16, 16)
    block = scale_table(fmt, np.asarray(amax, np.float32).reshape(-1)[0])[scales[:rows, :cols // 16]]
    return (values * block[:, :, None]).reshape(rows, cols).astype(np.float32)


def tensor(state, name):
    """A weight as float32: stored dense (fp32 / fp16) or as NVFP4 (``X.q4`` for ``X.weight``)."""
    if name in state:
        return np.array(state[name], dtype=np.float32, order='C')
    base = name[:-len('weight')]
    if base + 'q4' in state:
        q = state[base + 'q4']
        return dequantize_nvfp4(q, state[base + 'q4_scales'], state[base + 'q4_amax'],
                                state[base + 'q4_fmt'], q.shape[1] * 2)
    raise KeyError(name)
