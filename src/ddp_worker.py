"""Multi-GPU / CPU DDP worker invoked via `torchrun --standalone --nproc_per_node=N -m src.ddp_worker`."""
import argparse
import json
import os
import numpy as np
import torch
import torch.distributed as dist
from .train import train_variant


def find_file(root, name):
    for directory, _, files in os.walk(root):
        if name in files:
            return os.path.join(directory, name)
    raise FileNotFoundError(name)


def default_base_bytes_cache():
    if os.path.isdir("/kaggle/working"):
        return "/kaggle/working/_cache_base_bytes.npy"
    return "/tmp/exp4_decoded_base_bytes.npy"


def ensure_base_bytes_from_bpe(input_dir, cache_path=None, seq_bytes=4096):
    """Losslessly unpack exp4-data shards back into raw UTF-8 uint8 bytes once per session (~45s)."""
    if cache_path is None:
        cache_path = default_base_bytes_cache()
    if os.path.exists(cache_path):
        return cache_path
    try:
        tok_path = find_file(input_dir, "tokenizer.json")
        s1 = find_file(input_dir, "hf_big_train_ids.npy")
        s2 = find_file(input_dir, "big2_train_ids.npy")
    except FileNotFoundError:
        return None
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tok_path)
    buf = bytearray()
    chunks = []
    for sp in (s1, s2):
        ids = np.load(sp, mmap_mode="r")
        for start in range(0, ids.shape[0], 2048):
            texts = tok.decode_batch(ids[start:start + 2048].tolist(), skip_special_tokens=False)
            raw = ("\x00".join(t.replace("<|sep|>", "\x00") for t in texts) + "\x00").encode("utf-8", errors="ignore")
            buf.extend(raw)
            nf = len(buf) // seq_bytes
            if nf > 0:
                take = nf * seq_bytes
                chunks.append(np.frombuffer(bytes(buf[:take]), dtype=np.uint8).reshape(nf, seq_bytes).copy())
                del buf[:take]
    arr = np.concatenate(chunks, axis=0)
    tmp_p = cache_path + ".tmp.npy"
    np.save(tmp_p, arr)
    os.replace(tmp_p, cache_path)
    print(f"[bytes] unpacked exp4 base shards -> {arr.shape} ({arr.size / 1e9:.2f} GB raw UTF-8)", flush=True)
    return cache_path


class MultiShardArray:
    """Zero-copy read-only mmap view over multiple (N_i, L) uint8 .npy shards (avoids 72 GB RAM across 8 TPU workers)."""

    def __init__(self, arrays):
        self.arrays = [a for a in arrays if a.shape[0] > 0]
        assert self.arrays, "MultiShardArray requires at least one non-empty shard"
        self.seq_len = int(self.arrays[0].shape[1])
        self.offsets = np.cumsum([0] + [int(a.shape[0]) for a in self.arrays])
        self.shape = (int(self.offsets[-1]), self.seq_len)
        self.size = self.shape[0] * self.shape[1]
        self.dtype = self.arrays[0].dtype

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            i = int(idx)
            if i < 0:
                i += self.shape[0]
            s = int(np.searchsorted(self.offsets, i, side="right")) - 1
            return self.arrays[s][i - int(self.offsets[s])]
        if isinstance(idx, slice):
            idx = np.arange(*idx.indices(self.shape[0]))
        arr_idx = np.asarray(idx, dtype=np.int64)
        out = np.empty((len(arr_idx), self.seq_len), dtype=self.dtype)
        shards = np.searchsorted(self.offsets, arr_idx, side="right") - 1
        for s in np.unique(shards):
            sel = shards == s
            out[sel] = self.arrays[int(s)][arr_idx[sel] - int(self.offsets[int(s)])]
        return out


def find_all_matching(root, prefix, suffix):
    found = {}
    for directory, _, files in os.walk(root):
        for name in files:
            if name.startswith(prefix) and name.endswith(suffix):
                found.setdefault(name, os.path.join(directory, name))
    return [found[k] for k in sorted(found)]


def load_big_shards(input_dir, vocab=32768, return_mask=True, cooldown_only=False):
    def _load(name):
        return np.load(find_file(input_dir, name), mmap_mode="r")

    if vocab == 256:
        parts = []
        if cooldown_only:
            # High-density WSD cooldown: ClimbMix/Ultra-FineWeb/TxT360/NuminaMath/OpenStax + Code/STEM shards.
            for cd_name in ("cooldown_bytes.npy", "hf_extra7_bytes.npy", "hf_extra8_bytes.npy"):
                try:
                    parts.append(_load(cd_name))
                except FileNotFoundError:
                    pass
        if not parts:
            try:
                parts.append(_load("local_base_bytes.npy"))
            except FileNotFoundError:
                cached = ensure_base_bytes_from_bpe(input_dir)
                if cached and os.path.exists(cached):
                    parts.append(np.load(cached, mmap_mode="r"))
            for fixed_name in ("wiki_bytes.npy", "train_bytes.npy", "cooldown_bytes.npy"):
                try:
                    parts.append(_load(fixed_name))
                except FileNotFoundError:
                    pass
            for extra_path in find_all_matching(input_dir, "hf_extra", "_bytes.npy"):
                parts.append(np.load(extra_path, mmap_mode="r"))
            for mega_path in find_all_matching(input_dir, "mega_", "_bytes.npy"):
                parts.append(np.load(mega_path, mmap_mode="r"))
        if parts:
            train_ids = MultiShardArray(parts) if len(parts) > 1 else parts[0]
            val_ids = _load("val_bytes.npy")
            if not return_mask:
                return train_ids, None, val_ids, None
            train_mask = np.ones(train_ids.shape, dtype=bool)
            val_mask = np.ones(val_ids.shape, dtype=bool)
            return train_ids, train_mask, val_ids, val_mask

    try:
        train_ids = np.concatenate([_load("hf_big_train_ids.npy"), _load("big2_train_ids.npy")])
        val_ids = np.concatenate([_load("hf_big_val_ids.npy"), _load("big2_val_ids.npy")])
    except FileNotFoundError:
        train_ids = _load("train_ids.npy")
        val_ids = _load("val_ids.npy")
    try:
        train_ids = np.concatenate([train_ids, _load("nemotron_train_ids.npy")])
        val_ids = np.concatenate([val_ids, _load("nemotron_val_ids.npy")])
    except FileNotFoundError:
        pass
    train_mask = np.ones(train_ids.shape, dtype=bool)
    val_mask = np.ones(val_ids.shape, dtype=bool)
    return train_ids, train_mask, val_ids, val_mask


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--vae-ckpt", default="")
    parser.add_argument("--device-type", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args(argv)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world_size > 1

    if args.device_type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested by ddp_worker but unavailable")
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        backend = "nccl"
    else:
        device = "cpu"
        backend = "gloo"

    if use_ddp:
        dist.init_process_group(backend=backend)

    try:
        with open(args.config, encoding="utf-8") as handle:
            sweep = json.load(handle)
        cfg = sweep["common"]
        cfg["name"] = sweep["name"]
        cfg["model"]["vocab"] = cfg["data"].get("vocab", 32768)
        cfg["train"]["out"] = args.out_dir
        orig_ga = cfg["train"].get("grad_acc", 1)
        if world_size > 1 and orig_ga >= world_size and orig_ga % world_size == 0:
            cfg["train"]["grad_acc"] = orig_ga // world_size
        if local_rank == 0:
            print(
                f"[ddp_worker] world_size={world_size} batch={cfg['train']['batch']} "
                f"grad_acc={cfg['train']['grad_acc']} out={args.out_dir}",
                flush=True,
            )

        vae_state = None
        if args.vae_ckpt:
            vae_state = torch.load(args.vae_ckpt, map_location="cpu", weights_only=True)

        train_ids, train_mask, val_ids, val_mask = load_big_shards(args.input_dir, vocab=cfg["model"]["vocab"])
        train_variant(
            cfg,
            device,
            train_ids,
            train_mask,
            val_ids,
            val_mask,
            seed=sweep.get("seed", 1337),
            pretrained_vae_state=vae_state,
        )
    finally:
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
