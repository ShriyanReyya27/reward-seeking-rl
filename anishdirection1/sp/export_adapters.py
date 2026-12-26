"""Export LoRA adapters from Tinker training states in external (HF/PEFT) format and download them, for norm analysis.

Tinker no longer serves checkpoint archives; this loads each training state, calls save_weights_external (TTL 2 days),
and downloads the files from get_external_weights_urls into OUT/<label>/. Nothing is trained or sampled.

    python sp/export_adapters.py OUT label=tinker://...weights/... [label=fresh] ...
    label=fresh  -> a new rank-8 LoRA on the base model with no training (the "none" start)
"""
import os
import sys
import urllib.request

import tinker

BASE = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16:peft:262144"


def main():
    out = sys.argv[1]
    sc = tinker.ServiceClient()
    rc = sc.create_rest_client()
    for arg in sys.argv[2:]:
        label, path = arg.split("=", 1)
        dest = os.path.join(out, label)
        if os.path.exists(os.path.join(dest, "DONE")):
            print("skip", label); continue
        os.makedirs(dest, exist_ok=True)
        if path == "fresh":
            tc = sc.create_lora_training_client(base_model=BASE, rank=8, seed=0)
        else:
            tc = sc.create_training_client_from_state(path)
        r = tc.save_weights_external(f"sp-norms-{label}", ttl_seconds=2 * 86400).result()
        ext = getattr(r, "path", None) or getattr(r, "tinker_path", None) or str(r)
        print(label, "external:", ext, flush=True)
        urls = rc.get_external_weights_urls(ext).result()
        items = getattr(urls, "urls", None) or getattr(urls, "files", None) or urls
        print(label, "url object fields:", [k for k in dir(urls) if not k.startswith("_")][:12], flush=True)
        if isinstance(items, dict):
            items = list(items.items())
        n = 0
        for it in items:
            if isinstance(it, tuple):
                name, url = it
            else:
                name = getattr(it, "filename", None) or getattr(it, "name", None) or getattr(it, "path", "file")
                url = getattr(it, "url", None) or str(it)
            name = os.path.basename(str(name))
            urllib.request.urlretrieve(url, os.path.join(dest, name))
            n += 1
            print(label, "downloaded", name, os.path.getsize(os.path.join(dest, name)), flush=True)
        open(os.path.join(dest, "DONE"), "w").write(ext + "\n")
        print(label, "files", n, flush=True)


if __name__ == "__main__":
    main()
