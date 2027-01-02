#!/usr/bin/env python3
"""An independent numpy decoder of one EXL3 linear (ExLlamaV3's trellis: see src/exl3.rs), to
check oxinfer's against, and optionally the decoded weight against the float release's.

  tools/ref_exl3.py DIR NAME OUT.f32 [ORIGINAL_REPO]

DIR: a folder of EXL3 safetensors; NAME: the linear (`model.language_model.layers.0.self_attn.k_proj`);
OUT.f32: the weight `[n_out, n_in]` written as float32, which
`OXINFER_EXL3_REF=DIR,NAME,OUT.f32 cargo test --release --lib exl3 -- --ignored` compares with.
With ORIGINAL_REPO (a Hugging Face id holding `NAME.weight` in bf16) the tensor's bytes are
fetched by range and the relative error and correlation printed.
"""
import json, struct, sys, subprocess, numpy as np, glob, os
D = sys.argv[1]; NAME = sys.argv[2]; ORIG = sys.argv[4] if len(sys.argv) > 4 else None
def hdr(path):
    with open(path,'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]; return json.loads(f.read(n)), 8+n
def local(name):
    for p in sorted(glob.glob(os.path.join(D,'*.safetensors'))):
        h, off = hdr(p)
        if name in h:
            t = h[name]; a,b = t['data_offsets']
            with open(p,'rb') as f:
                f.seek(off+a); return t, f.read(b-a)
    raise KeyError(name)
def remote(repo, name):
    url = lambda f: f"https://huggingface.co/{repo}/resolve/main/{f}"
    idx = json.loads(subprocess.run(['curl','-sL',url('model.safetensors.index.json')],capture_output=True,check=True).stdout)
    f = idx['weight_map'][name]
    n = struct.unpack('<Q', subprocess.run(['curl','-sL','-r','0-7',url(f)],capture_output=True,check=True).stdout)[0]
    h = json.loads(subprocess.run(['curl','-sL','-r',f'8-{7+n}',url(f)],capture_output=True,check=True).stdout)
    t = h[name]; a,b = t['data_offsets']
    return t, subprocess.run(['curl','-sL','-r',f'{8+n+a}-{8+n+b-1}',url(f)],capture_output=True,check=True).stdout
t, tb = local(NAME+'.trellis'); kt, nt, words = t['shape']
suh = np.frombuffer(local(NAME+'.suh')[1], np.float16).astype(np.float64)
svh = np.frombuffer(local(NAME+'.svh')[1], np.float16).astype(np.float64)
ring = np.frombuffer(tb, '<u4').reshape(kt, nt, words//2)
bits = np.unpackbits(ring.astype('>u4').view(np.uint8).reshape(kt, nt, -1), axis=-1)  # MSB first
R = bits.shape[-1]; K = words/16; kb = int(K); half = K != kb
ends = np.cumsum([kb + (1 if half and i%2 else 0) for i in range(256)])
states = np.zeros((kt, nt, 256), np.uint32)
for j in range(16):
    states = (states << 1) | bits[:, :, (ends - 16 + j) % R]
def has(name):
    try: local(name); return True
    except KeyError: return False
f16 = lambda b: np.asarray(b, np.uint16).view(np.float16).astype(np.float64)
if has(NAME+'.mul1'):
    x = (states * np.uint32(0x83DCD12D)).astype(np.uint32)
    s = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)
    vals = ((1024.0 + s) * f16([0x1eee])[0] + f16([0xc931])[0]).astype(np.float16).astype(np.float64)
else:
    x = (states * np.uint32(0xCBAC1FED)).astype(np.uint32) if has(NAME+'.mcg') else (states * np.uint32(89226354) + np.uint32(64248484)).astype(np.uint32)
    x = (x & np.uint32(0x8fff8fff)) ^ np.uint32(0x3b603b60)
    vals = (f16(x & 0xffff) + f16(x >> 16)).astype(np.float16).astype(np.float64)
perm = np.zeros(256, int)
for tt in range(32):
    r0 = (tt % 4) * 2; c0 = tt // 4
    for j,(r,c) in enumerate([(r0,c0),(r0+1,c0),(r0+8,c0),(r0+9,c0),(r0,c0+8),(r0+1,c0+8),(r0+8,c0+8),(r0+9,c0+8)]):
        perm[tt*8+j] = r*16+c
tiles = np.zeros_like(vals); tiles[:, :, perm] = vals
Q = tiles.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3).reshape(kt*16, nt*16)
H = np.array([[1.0]])
while H.shape[0] < 128: H = np.block([[H, H],[H, -H]])
H /= np.sqrt(128)
k, n = Q.shape
W = np.einsum('ab,gbn->gan', H, Q.reshape(k//128, 128, n)).reshape(k, n) * suh[:, None]
W = (W.reshape(k, n//128, 128) @ H).reshape(k, n) * svh[None, :]
W = W.T   # [out, in]
W.astype('<f4').tofile(sys.argv[3])
print(NAME, 'K', K, 'decoded', W.shape)
if ORIG:
    ot, ob = remote(ORIG, NAME+'.weight')
    O = (np.frombuffer(ob, '<u2').astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(ot['shape'])
    W = W[:O.shape[0], :O.shape[1]]
    print('against', ORIG, O.shape, 'relative error', np.linalg.norm(W-O)/np.linalg.norm(O), 'correlation', np.corrcoef(W.ravel(), O.ravel())[0,1])
