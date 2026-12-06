# Local review experiment

The deterministic review card is the reference workflow for the pilot. The optional local model proposes the next check and cites the forecast plus one observed signal.

In an initial run on ranks 1, 5 and 10 from six locations, both prompt-only modes abstained on all 18 cases. The tool-request model tried to cite unavailable fields such as shelf position. The one-call model cited evidence-block names where the application expected individual fields. The evidence-first revision defines the permitted actions and available forecast and context fields in the model's JSON schema. The application validates the reply and renders cited values directly from the case.

## Comparison on a separate set of cases

Run both workflows on ranks 2, 6 and 9 from the same six locations, alternate which workflow goes first, and withhold the stockout outcomes. Warm the same Qwen2.5-3B Instruct Q4_K_M model once. Measure proposal acceptance, calls and elapsed model time on a four-thread x86-64 CPU. The 18 cases come from a single historical date.

| Workflow | Valid proposals | Forecast and context citations | Median model calls | Median model time |
| --- | ---: | ---: | ---: | ---: |
| Original tool requests | 0 / 18 | 0 / 18 | 6 | 12.94 s |
| One call with schema constraints | 18 / 18 | 18 / 18 | 1 | 4.61 s |

Every accepted proposal chose to check the next planned replenishment. Across the 18 cases, the model cited four different context fields. Keep the deterministic card as the default until a blinded reviewer study measures recommendation appropriateness and time to a correct disposition. The timed runs include abstentions and measure model response time.

## Reproduce

Use the publisher's [Q4_K_M model file](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/blob/cc1e68eea5f05f88f41a6de1fc73110178f23715/qwen2.5-3b-instruct-q4_k_m.gguf) and the CPU build of [llama.cpp b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977). The executable receives the verified local model file.

```sh
printf '%s  %s\n' '626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d' qwen2.5-3b-instruct-q4_k_m.gguf | sha256sum -c
llama-server -m qwen2.5-3b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 8080 \
  --threads 4 --threads-batch 4 --parallel 1 --ctx-size 2048 -ngl 0
```

In a second shell, run the paired audit. The results include the raw model replies, accepted evidence and per-case timings. Latency depends on the runtime and hardware.

```sh
python review_audit.py --engine llama.cpp --port 8080 \
  --model Qwen2.5-3B-Instruct-Q4_K_M --model-file qwen2.5-3b-instruct-q4_k_m.gguf \
  --runtime-label 'llama.cpp b12977, x86-64 CPU, 4 threads' --out .tmp/review_audit.json
```

[Per-case results and traces](review_audit.json)
