"""Build the request list of the time-boxed LLM benchmark (bench/llm_requests.txt).

Each request: chat prompt "summarise this document in Japanese" + a chunk of real
text from this repository (docs, Rust and Python sources), tokenised with the
model's own tokenizer (fpt-llm encode --chat).  One line per request:
    <max_new> <id> <id> ...
"""
import glob
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODEL = os.path.join(ROOT, "models/meta-llama-3.1-8b-instruct-q4_0.gguf")
FPT = os.path.join(ROOT, "target/release/fpt-llm")


def main():
    max_new = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    max_prompt = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    files = sorted(glob.glob(os.path.join(ROOT, "docs/*.md")) + glob.glob(os.path.join(ROOT, "src/**/*.rs"), recursive=True)
                   + glob.glob(os.path.join(ROOT, "bench/*.py")))
    chunks = []
    for f in files:
        text = open(f, encoding="utf-8", errors="replace").read()
        for i in range(0, len(text), 5000):
            part = text[i:i + 5000]
            if len(part) > 1500:
                chunks.append((os.path.relpath(f, ROOT), part))
    out = []
    for name, part in chunks:
        user = f"次の文書（{name}）の内容を日本語で要約し、重要な点を箇条書きで説明してください。\n\n{part}"
        ids = subprocess.run([FPT, "encode", MODEL, user, "--chat"], check=True, capture_output=True, text=True).stdout.split()
        if len(ids) <= max_prompt:
            out.append(f"{max_new} " + " ".join(ids))
        if len(out) >= 40:
            break
    path = os.path.join(ROOT, "bench/llm_requests.txt")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    lens = [len(line.split()) - 1 for line in out]
    print(f"{len(out)} requests, prompt tokens min {min(lens)} mean {sum(lens) / len(lens):.0f} max {max(lens)}, max_new {max_new} -> {path}")


if __name__ == "__main__":
    main()
