# Retrieval Model Catalog

Indexed runs: 200. Historical directories are preserved; `outputs/retrieval/best/` provides stable aliases.

## Best saved adapter per model and variant

| model | variant | NDCG@10 | seed | trainable | alias | directory |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `qwen3-0.6b` | `afflora` | 0.757961 | 44 | 263168 | `outputs/retrieval/best/qwen3-0.6b__afflora` | `qwen3-0.6b__afflora__r128__scale18__bias0.5__seed44__20260525-093222` |
| `qwen3-0.6b` | `afflora_hidden_lora` | 0.746259 | 42 | 2425856 | `outputs/retrieval/best/qwen3-0.6b__afflora-hidden-lora` | `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale10__bias1__hidden-r8__seed42__20260525-085127` |
| `qwen3-0.6b` | `emb_lora` | 0.762113 | 42 | 1221544 | `outputs/retrieval/best/qwen3-0.6b__emb-lora` | `qwen3-0.6b__emb-lora__r8__seed42__20260525-100826` |
| `qwen3-0.6b` | `hidden_lora` | 0.770427 | 45 | 4587520 | `outputs/retrieval/best/qwen3-0.6b__hidden-lora` | `qwen3-0.6b__hidden-lora__r16__seed45__20260522-123157` |
| `qwen3-4b` | `afflora` | 0.809497 | 43 | 1313280 | `outputs/retrieval/best/qwen3-4b__afflora` | `qwen3-4b__afflora__r256__scale18__bias0.5__seed43__20260525-111310` |
| `qwen3-4b` | `hidden_lora` | 0.781628 | 42 | 2949120 | `outputs/retrieval/best/qwen3-4b__hidden-lora` | `qwen3-4b__hidden-lora__r4__seed42__20260522-160124` |
| `qwen3-8b` | `afflora` | 0.803287 | 42 | 1052672 | `outputs/retrieval/best/qwen3-8b__afflora` | `qwen3-8b__afflora__r128__scale10__bias0.5__seed42__20260525-120731` |
| `qwen3-8b` | `hidden_lora` | 0.813313 | 42 | 30670848 | `outputs/retrieval/best/qwen3-8b__hidden-lora` | `qwen3-8b__hidden-lora__r32__seed42__20260522-175608` |

## Multi-seed aggregates

Prefer these means over a single best run when comparing methods.

| configuration | runs | seeds | mean NDCG@10 | std | range |
| --- | ---: | --- | ---: | ---: | --- |
| `qwen3-0.6b__afflora__r128__scale18__bias0.5` | 3 | `42,43,44` | 0.755103 | 0.002543 | 0.753090–0.757961 |
| `qwen3-0.6b__afflora__r128__scale14__bias0.5` | 3 | `42,43,44` | 0.750174 | 0.004175 | 0.746868–0.754865 |
| `qwen3-0.6b__afflora__r128__scale10__bias0.5` | 3 | `42,43,44` | 0.742132 | 0.010394 | 0.733548–0.753688 |
| `qwen3-0.6b__afflora__r64__scale14__bias0.5` | 3 | `42,43,44` | 0.732731 | 0.006147 | 0.725911–0.737846 |
| `qwen3-0.6b__afflora__r64__scale14__bias1` | 3 | `42,43,44` | 0.730843 | 0.006050 | 0.724816–0.736916 |
| `qwen3-0.6b__afflora__r32__scale18__bias0.5` | 3 | `42,43,44` | 0.725917 | 0.009238 | 0.717340–0.735697 |
| `qwen3-0.6b__afflora__r32__scale14__bias0.5` | 3 | `42,43,44` | 0.721159 | 0.007188 | 0.715425–0.729223 |
| `qwen3-0.6b__afflora__r64__scale10__bias1` | 3 | `42,43,44` | 0.720895 | 0.003202 | 0.717248–0.723242 |
| `qwen3-0.6b__afflora__r64__scale10__bias0.5` | 4 | `42,43,44` | 0.720377 | 0.002638 | 0.718215–0.723583 |
| `qwen3-0.6b__afflora__r64__scale5__bias0.5` | 3 | `42,43,44` | 0.717738 | 0.006625 | 0.711924–0.724951 |
| `qwen3-0.6b__afflora__r16__scale14__bias0.5` | 3 | `42,43,44` | 0.716893 | 0.008598 | 0.711899–0.726821 |
| `qwen3-0.6b__afflora__r16__scale18__bias0.5` | 3 | `42,43,44` | 0.716413 | 0.004982 | 0.710712–0.719933 |
| `qwen3-0.6b__afflora__r32__scale10__bias0.5` | 3 | `42,43,44` | 0.715923 | 0.009209 | 0.708773–0.726315 |
| `qwen3-0.6b__afflora__r64__scale5__bias1` | 3 | `42,43,44` | 0.712399 | 0.001596 | 0.710558–0.713387 |
| `qwen3-0.6b__afflora__r16__scale10__bias0.5` | 3 | `42,43,44` | 0.711618 | 0.009086 | 0.704852–0.721945 |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale14__bias1__hidden-r8` | 3 | `42,43,44` | 0.733942 | 0.016859 | 0.714489–0.744324 |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale10__bias0.5__hidden-r8` | 3 | `42,43,44` | 0.732695 | 0.013014 | 0.718705–0.744441 |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale14__bias0.5__hidden-r8` | 3 | `42,43,44` | 0.731733 | 0.016373 | 0.713587–0.745400 |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale10__bias1__hidden-r8` | 3 | `42,43,44` | 0.731415 | 0.017707 | 0.711817–0.746259 |
| `qwen3-0.6b__emb-lora__r8` | 3 | `42,43,44` | 0.751958 | 0.008807 | 0.746401–0.762113 |
| `qwen3-0.6b__emb-lora__r4` | 3 | `42,43,44` | 0.726351 | 0.006022 | 0.719649–0.731305 |
| `qwen3-0.6b__emb-lora__r2` | 3 | `42,43,44` | 0.708682 | 0.006807 | 0.701852–0.715465 |
| `qwen3-0.6b__emb-lora__r1` | 4 | `42,43,44` | 0.701019 | 0.001647 | 0.698716–0.702630 |
| `qwen3-0.6b__hidden-lora__r16` | 5 | `42,43,44,45,46` | 0.752477 | 0.017627 | 0.726143–0.770427 |
| `qwen3-0.6b__hidden-lora__r4` | 3 | `42,43,44` | 0.727329 | 0.011308 | 0.717364–0.739618 |
| `qwen3-0.6b__hidden-lora__r8` | 3 | `42,43,44` | 0.727278 | 0.012195 | 0.714689–0.739035 |
| `qwen3-0.6b__hidden-lora__layers-9__r13` | 3 | `42,43,44` | 0.719312 | 0.006995 | 0.712832–0.726727 |
| `qwen3-0.6b__hidden-lora__layers-6__r13` | 3 | `42,43,44` | 0.719218 | 0.002200 | 0.717386–0.721658 |
| `qwen3-0.6b__hidden-lora__layers-21__r13` | 3 | `42,43,44` | 0.717107 | 0.003120 | 0.713505–0.718948 |
| `qwen3-0.6b__hidden-lora__layers-12__r13` | 3 | `42,43,44` | 0.714383 | 0.002627 | 0.711726–0.716978 |
| `qwen3-0.6b__hidden-lora__layers-3__r13` | 3 | `42,43,44` | 0.706002 | 0.001384 | 0.704475–0.707173 |
| `qwen3-0.6b__hidden-lora__layers-0__r13` | 3 | `42,43,44` | 0.704153 | 0.002494 | 0.701587–0.706569 |
| `qwen3-0.6b__hidden-lora__layers-18__r13` | 3 | `42,43,44` | 0.700912 | 0.005057 | 0.695659–0.705748 |
| `qwen3-0.6b__hidden-lora__layers-27__r13` | 3 | `42,43,44` | 0.700233 | 0.001937 | 0.699055–0.702468 |
| `qwen3-0.6b__hidden-lora__layers-27__r3` | 2 | `42` | 0.697426 | 0.000000 | 0.697426–0.697426 |
| `qwen3-4b__afflora__r256__scale18__bias0.5` | 3 | `42,43,44` | 0.802110 | 0.007004 | 0.795566–0.809497 |
| `qwen3-4b__afflora__r256__scale10__bias0.5` | 3 | `42,43,44` | 0.799471 | 0.006458 | 0.792014–0.803246 |
| `qwen3-4b__afflora__r256__scale14__bias0.5` | 3 | `42,43,44` | 0.797278 | 0.009317 | 0.786752–0.804469 |
| `qwen3-4b__afflora__r128__scale10__bias0.5` | 3 | `42,43,44` | 0.792063 | 0.001071 | 0.791185–0.793255 |
| `qwen3-4b__afflora__r128__scale18__bias0.5` | 3 | `42,43,44` | 0.791756 | 0.002437 | 0.789442–0.794299 |
| `qwen3-4b__afflora__r64__scale18__bias0.5` | 3 | `42,43,44` | 0.789591 | 0.003379 | 0.786369–0.793107 |
| `qwen3-4b__afflora__r64__scale14__bias0.5` | 3 | `42,43,44` | 0.788558 | 0.004687 | 0.783886–0.793261 |
| `qwen3-4b__afflora__r128__scale14__bias0.5` | 3 | `42,43,44` | 0.788293 | 0.012452 | 0.774368–0.798356 |
| `qwen3-4b__afflora__r64__scale10__bias0.5` | 3 | `42,43,44` | 0.785511 | 0.006445 | 0.779498–0.792315 |
| `qwen3-4b__hidden-lora__r64` | 3 | `42,43,44` | 0.767339 | 0.018194 | 0.746443–0.779672 |
| `qwen3-4b__hidden-lora__r32` | 3 | `42,43,44` | 0.765342 | 0.013801 | 0.749981–0.776698 |
| `qwen3-4b__hidden-lora__r8` | 3 | `42,43,44` | 0.763807 | 0.008068 | 0.754580–0.769531 |
| `qwen3-4b__hidden-lora__r4` | 3 | `42,43,44` | 0.753784 | 0.024627 | 0.734860–0.781628 |
| `qwen3-4b__hidden-lora__r16` | 3 | `42,43,44` | 0.752467 | 0.019795 | 0.730304–0.768388 |
| `qwen3-8b__afflora__r128__scale18__bias0.5` | 3 | `42,43,44` | 0.795128 | 0.004110 | 0.790583–0.798583 |
| `qwen3-8b__afflora__r256__scale14__bias0.5` | 3 | `42,43,44` | 0.794248 | 0.006731 | 0.787926–0.801323 |
| `qwen3-8b__afflora__r128__scale10__bias0.5` | 3 | `42,43,44` | 0.793137 | 0.008857 | 0.786977–0.803287 |
| `qwen3-8b__afflora__r256__scale10__bias0.5` | 3 | `42,43,44` | 0.790695 | 0.008618 | 0.780896–0.797094 |
| `qwen3-8b__afflora__r64__scale10__bias0.5` | 3 | `42,43,44` | 0.788795 | 0.004646 | 0.783697–0.792792 |
| `qwen3-8b__afflora__r64__scale14__bias0.5` | 3 | `42,43,44` | 0.788589 | 0.001231 | 0.787224–0.789615 |
| `qwen3-8b__afflora__r64__scale18__bias0.5` | 3 | `42,43,44` | 0.788251 | 0.002485 | 0.785443–0.790166 |
| `qwen3-8b__afflora__r256__scale18__bias0.5` | 3 | `42,43,44` | 0.769090 | 0.034939 | 0.731161–0.799963 |
| `qwen3-8b__afflora__r128__scale14__bias0.5` | 3 | `42,43,44` | 0.750952 | 0.065859 | 0.675881–0.799012 |
| `qwen3-8b__hidden-lora__r32` | 3 | `42,43,44` | 0.799157 | 0.012324 | 0.790817–0.813313 |
| `qwen3-8b__hidden-lora__r16` | 3 | `42,43,44` | 0.793395 | 0.002113 | 0.791198–0.795412 |
| `qwen3-8b__hidden-lora__r4` | 3 | `42,43,44` | 0.786808 | 0.006127 | 0.780443–0.792665 |
| `qwen3-8b__hidden-lora__r64` | 3 | `42,43,44` | 0.786485 | 0.010844 | 0.774263–0.794954 |
| `qwen3-8b__hidden-lora__r8` | 3 | `42,43,44` | 0.782092 | 0.007241 | 0.774135–0.788294 |

## All runs

| readable name | NDCG@10 | directory |
| --- | ---: | --- |
| `qwen3-0.6b__afflora__r128__scale18__bias0.5__seed44` | 0.757961 | `qwen3-0.6b__afflora__r128__scale18__bias0.5__seed44__20260525-093222` |
| `qwen3-0.6b__afflora__r128__scale14__bias0.5__seed42` | 0.754865 | `qwen3-0.6b__afflora__r128__scale14__bias0.5__seed42__20260525-092621` |
| `qwen3-0.6b__afflora__r128__scale18__bias0.5__seed42` | 0.754260 | `qwen3-0.6b__afflora__r128__scale18__bias0.5__seed42__20260525-092924` |
| `qwen3-0.6b__afflora__r128__scale10__bias0.5__seed42` | 0.753688 | `qwen3-0.6b__afflora__r128__scale10__bias0.5__seed42__20260525-092314` |
| `qwen3-0.6b__afflora__r128__scale18__bias0.5__seed43` | 0.753090 | `qwen3-0.6b__afflora__r128__scale18__bias0.5__seed43__20260525-093216` |
| `qwen3-0.6b__afflora__r128__scale14__bias0.5__seed43` | 0.748790 | `qwen3-0.6b__afflora__r128__scale14__bias0.5__seed43__20260525-092913` |
| `qwen3-0.6b__afflora__r128__scale14__bias0.5__seed44` | 0.746868 | `qwen3-0.6b__afflora__r128__scale14__bias0.5__seed44__20260525-092921` |
| `qwen3-0.6b__afflora__r128__scale10__bias0.5__seed43` | 0.739160 | `qwen3-0.6b__afflora__r128__scale10__bias0.5__seed43__20260525-092516` |
| `qwen3-0.6b__afflora__r64__scale14__bias0.5__seed42` | 0.737846 | `qwen3-0.6b__afflora__r64__scale14__bias0.5__seed42__20260525-074920` |
| `qwen3-0.6b__afflora__r64__scale14__bias1__seed43` | 0.736916 | `qwen3-0.6b__afflora__r64__scale14__bias1__seed43__20260525-080120` |
| `qwen3-0.6b__afflora__r32__scale18__bias0.5__seed44` | 0.735697 | `qwen3-0.6b__afflora__r32__scale18__bias0.5__seed44__20260525-092259` |
| `qwen3-0.6b__afflora__r64__scale14__bias0.5__seed43` | 0.734436 | `qwen3-0.6b__afflora__r64__scale14__bias0.5__seed43__20260525-075825` |
| `qwen3-0.6b__afflora__r128__scale10__bias0.5__seed44` | 0.733548 | `qwen3-0.6b__afflora__r128__scale10__bias0.5__seed44__20260525-092607` |
| `qwen3-0.6b__afflora__r64__scale14__bias1__seed42` | 0.730796 | `qwen3-0.6b__afflora__r64__scale14__bias1__seed42__20260525-074920` |
| `qwen3-0.6b__afflora__r32__scale14__bias0.5__seed44` | 0.729223 | `qwen3-0.6b__afflora__r32__scale14__bias0.5__seed44__20260525-091951` |
| `qwen3-0.6b__afflora__r16__scale14__bias0.5__seed42` | 0.726821 | `qwen3-0.6b__afflora__r16__scale14__bias0.5__seed42__20260525-090747` |
| `qwen3-0.6b__afflora__r32__scale10__bias0.5__seed44` | 0.726315 | `qwen3-0.6b__afflora__r32__scale10__bias0.5__seed44__20260525-091643` |
| `qwen3-0.6b__afflora__r64__scale14__bias0.5__seed44` | 0.725911 | `qwen3-0.6b__afflora__r64__scale14__bias0.5__seed44__20260525-081027` |
| `qwen3-0.6b__afflora__r64__scale5__bias0.5__seed42` | 0.724951 | `qwen3-0.6b__afflora__r64__scale5__bias0.5__seed42__20260525-074313` |
| `qwen3-0.6b__afflora__r64__scale14__bias1__seed44` | 0.724816 | `qwen3-0.6b__afflora__r64__scale14__bias1__seed44__20260525-081030` |
| `qwen3-0.6b__afflora__r32__scale18__bias0.5__seed42` | 0.724714 | `qwen3-0.6b__afflora__r32__scale18__bias0.5__seed42__20260525-091958` |
| `qwen3-0.6b__afflora__r64__scale10__bias0.5__seed44` | 0.723583 | `qwen3-0.6b__afflora__r64__scale10__bias0.5__seed44__20260525-080728` |
| `qwen3-0.6b__afflora__r64__scale10__bias1__seed44` | 0.723242 | `qwen3-0.6b__afflora__r64__scale10__bias1__seed44__20260525-080730` |
| `qwen3-0.6b__afflora__r64__scale10__bias1__seed42` | 0.722196 | `qwen3-0.6b__afflora__r64__scale10__bias1__seed42__20260525-074612` |
| `qwen3-0.6b__afflora__r16__scale10__bias0.5__seed42` | 0.721945 | `qwen3-0.6b__afflora__r16__scale10__bias0.5__seed42__20260525-090346` |
| `qwen3-0.6b__afflora__r64__scale10__bias0.5__seed43` | 0.721494 | `qwen3-0.6b__afflora__r64__scale10__bias0.5__seed43__20260525-075526` |
| `qwen3-0.6b__afflora__r16__scale18__bias0.5__seed42` | 0.719933 | `qwen3-0.6b__afflora__r16__scale18__bias0.5__seed42__20260525-091048` |
| `qwen3-0.6b__afflora__r32__scale14__bias0.5__seed42` | 0.718827 | `qwen3-0.6b__afflora__r32__scale14__bias0.5__seed42__20260525-091653` |
| `qwen3-0.6b__afflora__r16__scale18__bias0.5__seed44` | 0.718592 | `qwen3-0.6b__afflora__r16__scale18__bias0.5__seed44__20260525-091337` |
| `qwen3-0.6b__afflora__r64__scale10__bias0.5__seed42` | 0.718215 | `qwen3-0.6b__afflora__r64__scale10__bias0.5__seed42__20260525-073206` |
| `qwen3-0.6b__afflora__r64__scale10__bias0.5__seed42` | 0.718215 | `qwen3-0.6b__afflora__r64__scale10__bias0.5__seed42__20260525-074612` |
| `qwen3-0.6b__afflora__r32__scale18__bias0.5__seed43` | 0.717340 | `qwen3-0.6b__afflora__r32__scale18__bias0.5__seed43__20260525-092208` |
| `qwen3-0.6b__afflora__r64__scale10__bias1__seed43` | 0.717248 | `qwen3-0.6b__afflora__r64__scale10__bias1__seed43__20260525-075816` |
| `qwen3-0.6b__afflora__r64__scale5__bias0.5__seed44` | 0.716338 | `qwen3-0.6b__afflora__r64__scale5__bias0.5__seed44__20260525-080425` |
| `qwen3-0.6b__afflora__r32__scale14__bias0.5__seed43` | 0.715425 | `qwen3-0.6b__afflora__r32__scale14__bias0.5__seed43__20260525-091905` |
| `qwen3-0.6b__afflora__r64__scale5__bias1__seed43` | 0.713387 | `qwen3-0.6b__afflora__r64__scale5__bias1__seed43__20260525-075519` |
| `qwen3-0.6b__afflora__r64__scale5__bias1__seed44` | 0.713253 | `qwen3-0.6b__afflora__r64__scale5__bias1__seed44__20260525-080427` |
| `qwen3-0.6b__afflora__r32__scale10__bias0.5__seed42` | 0.712681 | `qwen3-0.6b__afflora__r32__scale10__bias0.5__seed42__20260525-091352` |
| `qwen3-0.6b__afflora__r16__scale14__bias0.5__seed43` | 0.711960 | `qwen3-0.6b__afflora__r16__scale14__bias0.5__seed43__20260525-091000` |
| `qwen3-0.6b__afflora__r64__scale5__bias0.5__seed43` | 0.711924 | `qwen3-0.6b__afflora__r64__scale5__bias0.5__seed43__20260525-075216` |
| `qwen3-0.6b__afflora__r16__scale14__bias0.5__seed44` | 0.711899 | `qwen3-0.6b__afflora__r16__scale14__bias0.5__seed44__20260525-091035` |
| `qwen3-0.6b__afflora__r16__scale18__bias0.5__seed43` | 0.710712 | `qwen3-0.6b__afflora__r16__scale18__bias0.5__seed43__20260525-091301` |
| `qwen3-0.6b__afflora__r64__scale5__bias1__seed42` | 0.710558 | `qwen3-0.6b__afflora__r64__scale5__bias1__seed42__20260525-074313` |
| `qwen3-0.6b__afflora__r32__scale10__bias0.5__seed43` | 0.708773 | `qwen3-0.6b__afflora__r32__scale10__bias0.5__seed43__20260525-091603` |
| `qwen3-0.6b__afflora__r16__scale10__bias0.5__seed43` | 0.708056 | `qwen3-0.6b__afflora__r16__scale10__bias0.5__seed43__20260525-090651` |
| `qwen3-0.6b__afflora__r16__scale10__bias0.5__seed44` | 0.704852 | `qwen3-0.6b__afflora__r16__scale10__bias0.5__seed44__20260525-090735` |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale10__bias1__hidden-r8__seed42` | 0.746259 | `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale10__bias1__hidden-r8__seed42__20260525-085127` |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale14__bias0.5__hidden-r8__seed42` | 0.745400 | `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale14__bias0.5__hidden-r8__seed42__20260525-085127` |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale10__bias0.5__hidden-r8__seed42` | 0.744441 | `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale10__bias0.5__hidden-r8__seed42__20260525-073507` |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale14__bias1__hidden-r8__seed42` | 0.744324 | `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale14__bias1__hidden-r8__seed42__20260525-085127` |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale14__bias1__hidden-r8__seed43` | 0.743012 | `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale14__bias1__hidden-r8__seed43__20260525-085935` |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale14__bias0.5__hidden-r8__seed43` | 0.736211 | `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale14__bias0.5__hidden-r8__seed43__20260525-085535` |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale10__bias1__hidden-r8__seed43` | 0.736170 | `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale10__bias1__hidden-r8__seed43__20260525-085534` |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale10__bias0.5__hidden-r8__seed43` | 0.734938 | `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale10__bias0.5__hidden-r8__seed43__20260525-085534` |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale10__bias0.5__hidden-r8__seed44` | 0.718705 | `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale10__bias0.5__hidden-r8__seed44__20260525-085935` |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale14__bias1__hidden-r8__seed44` | 0.714489 | `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale14__bias1__hidden-r8__seed44__20260525-090336` |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale14__bias0.5__hidden-r8__seed44` | 0.713587 | `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale14__bias0.5__hidden-r8__seed44__20260525-090336` |
| `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale10__bias1__hidden-r8__seed44` | 0.711817 | `qwen3-0.6b__afflora-hidden-lora__aff-r64__scale10__bias1__hidden-r8__seed44__20260525-085935` |
| `qwen3-0.6b__emb-lora__r8__seed42` | 0.762113 | `qwen3-0.6b__emb-lora__r8__seed42__20260525-100826` |
| `qwen3-0.6b__emb-lora__r8__seed43` | 0.747361 | `qwen3-0.6b__emb-lora__r8__seed43__20260525-100826` |
| `qwen3-0.6b__emb-lora__r8__seed44` | 0.746401 | `qwen3-0.6b__emb-lora__r8__seed44__20260525-101137` |
| `qwen3-0.6b__emb-lora__r4__seed43` | 0.731305 | `qwen3-0.6b__emb-lora__r4__seed43__20260525-100410` |
| `qwen3-0.6b__emb-lora__r4__seed42` | 0.728100 | `qwen3-0.6b__emb-lora__r4__seed42__20260525-100226` |
| `qwen3-0.6b__emb-lora__r4__seed44` | 0.719649 | `qwen3-0.6b__emb-lora__r4__seed44__20260525-100826` |
| `qwen3-0.6b__emb-lora__r2__seed43` | 0.715465 | `qwen3-0.6b__emb-lora__r2__seed43__20260525-095924` |
| `qwen3-0.6b__emb-lora__r2__seed44` | 0.708730 | `qwen3-0.6b__emb-lora__r2__seed44__20260525-100046` |
| `qwen3-0.6b__emb-lora__r1__seed43` | 0.702630 | `qwen3-0.6b__emb-lora__r1__seed43__20260525-095332` |
| `qwen3-0.6b__emb-lora__r2__seed42` | 0.701852 | `qwen3-0.6b__emb-lora__r2__seed42__20260525-095730` |
| `qwen3-0.6b__emb-lora__r1__seed42` | 0.701365 | `qwen3-0.6b__emb-lora__r1__seed42__20260522-102902` |
| `qwen3-0.6b__emb-lora__r1__seed42` | 0.701365 | `qwen3-0.6b__emb-lora__r1__seed42__20260525-095029` |
| `qwen3-0.6b__emb-lora__r1__seed44` | 0.698716 | `qwen3-0.6b__emb-lora__r1__seed44__20260525-095334` |
| `qwen3-0.6b__frozen-base__eval-bs16__corpus-bs32__seed42` | 0.692451 | `qwen3-0.6b__frozen-base__eval-bs16__corpus-bs32__seed42__20260522-095132` |
| `qwen3-0.6b__full-finetune__seed42` | 0.773406 | `qwen3-0.6b__full-finetune__seed42__20260522-103207` |
| `qwen3-0.6b__hidden-lora__r16__seed45` | 0.770427 | `qwen3-0.6b__hidden-lora__r16__seed45__20260522-123157` |
| `qwen3-0.6b__hidden-lora__r16__seed43` | 0.761132 | `qwen3-0.6b__hidden-lora__r16__seed43__20260522-110246` |
| `qwen3-0.6b__hidden-lora__r16__seed42` | 0.761068 | `qwen3-0.6b__hidden-lora__r16__seed42__20260522-095220` |
| `qwen3-0.6b__hidden-lora__r16__seed44` | 0.743617 | `qwen3-0.6b__hidden-lora__r16__seed44__20260522-110246` |
| `qwen3-0.6b__hidden-lora__r4__seed42` | 0.739618 | `qwen3-0.6b__hidden-lora__r4__seed42__20260522-130336` |
| `qwen3-0.6b__hidden-lora__r8__seed42` | 0.739035 | `qwen3-0.6b__hidden-lora__r8__seed42__20260522-130748` |
| `qwen3-0.6b__hidden-lora__r8__seed43` | 0.728110 | `qwen3-0.6b__hidden-lora__r8__seed43__20260522-130750` |
| `qwen3-0.6b__hidden-lora__layers-9__r13__seed42` | 0.726727 | `qwen3-0.6b__hidden-lora__layers-9__r13__seed42__20260525-075216` |
| `qwen3-0.6b__hidden-lora__r16__seed46` | 0.726143 | `qwen3-0.6b__hidden-lora__r16__seed46__20260522-123157` |
| `qwen3-0.6b__hidden-lora__r4__seed44` | 0.725005 | `qwen3-0.6b__hidden-lora__r4__seed44__20260522-130336` |
| `qwen3-0.6b__hidden-lora__layers-6__r13__seed44` | 0.721658 | `qwen3-0.6b__hidden-lora__layers-6__r13__seed44__20260525-082836` |
| `qwen3-0.6b__hidden-lora__layers-21__r13__seed43` | 0.718948 | `qwen3-0.6b__hidden-lora__layers-21__r13__seed43__20260525-083706` |
| `qwen3-0.6b__hidden-lora__layers-21__r13__seed44` | 0.718869 | `qwen3-0.6b__hidden-lora__layers-21__r13__seed44__20260525-083706` |
| `qwen3-0.6b__hidden-lora__layers-6__r13__seed43` | 0.718610 | `qwen3-0.6b__hidden-lora__layers-6__r13__seed43__20260525-082835` |
| `qwen3-0.6b__hidden-lora__layers-9__r13__seed43` | 0.718378 | `qwen3-0.6b__hidden-lora__layers-9__r13__seed43__20260525-080127` |
| `qwen3-0.6b__hidden-lora__layers-6__r13__seed42` | 0.717386 | `qwen3-0.6b__hidden-lora__layers-6__r13__seed42__20260525-082835` |
| `qwen3-0.6b__hidden-lora__r4__seed43` | 0.717364 | `qwen3-0.6b__hidden-lora__r4__seed43__20260522-130336` |
| `qwen3-0.6b__hidden-lora__layers-12__r13__seed44` | 0.716978 | `qwen3-0.6b__hidden-lora__layers-12__r13__seed44__20260525-083135` |
| `qwen3-0.6b__hidden-lora__layers-9__r3__seed42` | 0.716015 | `qwen3-0.6b__hidden-lora__layers-9__r3__seed42__20260522-104902` |
| `qwen3-0.6b__hidden-lora__r8__seed44` | 0.714689 | `qwen3-0.6b__hidden-lora__r8__seed44__20260522-130750` |
| `qwen3-0.6b__hidden-lora__layers-12__r13__seed42` | 0.714447 | `qwen3-0.6b__hidden-lora__layers-12__r13__seed42__20260525-083133` |
| `qwen3-0.6b__hidden-lora__layers-21__r13__seed42` | 0.713505 | `qwen3-0.6b__hidden-lora__layers-21__r13__seed42__20260525-083703` |
| `qwen3-0.6b__hidden-lora__layers-9__r13__seed44` | 0.712832 | `qwen3-0.6b__hidden-lora__layers-9__r13__seed44__20260525-081324` |
| `qwen3-0.6b__hidden-lora__layers-12__r13__seed43` | 0.711726 | `qwen3-0.6b__hidden-lora__layers-12__r13__seed43__20260525-083134` |
| `qwen3-0.6b__hidden-lora__layers-3__r13__seed42` | 0.707173 | `qwen3-0.6b__hidden-lora__layers-3__r13__seed42__20260525-082536` |
| `qwen3-0.6b__hidden-lora__layers-0__r13__seed42` | 0.706569 | `qwen3-0.6b__hidden-lora__layers-0__r13__seed42__20260525-082230` |
| `qwen3-0.6b__hidden-lora__layers-3__r13__seed43` | 0.706357 | `qwen3-0.6b__hidden-lora__layers-3__r13__seed43__20260525-082536` |
| `qwen3-0.6b__hidden-lora__layers-18__r13__seed43` | 0.705748 | `qwen3-0.6b__hidden-lora__layers-18__r13__seed43__20260525-083422` |
| `qwen3-0.6b__hidden-lora__layers-3__r13__seed44` | 0.704475 | `qwen3-0.6b__hidden-lora__layers-3__r13__seed44__20260525-082537` |
| `qwen3-0.6b__hidden-lora__layers-0__r13__seed43` | 0.704304 | `qwen3-0.6b__hidden-lora__layers-0__r13__seed43__20260525-082230` |
| `qwen3-0.6b__hidden-lora__layers-27__r13__seed42` | 0.702468 | `qwen3-0.6b__hidden-lora__layers-27__r13__seed42__20260525-083942` |
| `qwen3-0.6b__hidden-lora__layers-0__r13__seed44` | 0.701587 | `qwen3-0.6b__hidden-lora__layers-0__r13__seed44__20260525-082230` |
| `qwen3-0.6b__hidden-lora__layers-18__r13__seed44` | 0.701327 | `qwen3-0.6b__hidden-lora__layers-18__r13__seed44__20260525-083423` |
| `qwen3-0.6b__hidden-lora__layers-18__r3__seed42` | 0.701056 | `qwen3-0.6b__hidden-lora__layers-18__r3__seed42__20260522-104902` |
| `qwen3-0.6b__hidden-lora__layers-0__r3__seed42` | 0.700156 | `qwen3-0.6b__hidden-lora__layers-0__r3__seed42__20260522-104901` |
| `qwen3-0.6b__hidden-lora__layers-27__r13__seed44` | 0.699177 | `qwen3-0.6b__hidden-lora__layers-27__r13__seed44__20260525-083946` |
| `qwen3-0.6b__hidden-lora__layers-27__r13__seed43` | 0.699055 | `qwen3-0.6b__hidden-lora__layers-27__r13__seed43__20260525-083945` |
| `qwen3-0.6b__hidden-lora__layers-27__r3__seed42` | 0.697426 | `qwen3-0.6b__hidden-lora__layers-27__r3__seed42__20260522-102630` |
| `qwen3-0.6b__hidden-lora__layers-27__r3__seed42` | 0.697426 | `qwen3-0.6b__hidden-lora__layers-27__r3__seed42__20260522-105039` |
| `qwen3-0.6b__hidden-lora__layers-18__r13__seed42` | 0.695659 | `qwen3-0.6b__hidden-lora__layers-18__r13__seed42__20260525-083420` |
| `qwen3-4b__afflora__r256__scale18__bias0.5__seed43` | 0.809497 | `qwen3-4b__afflora__r256__scale18__bias0.5__seed43__20260525-111310` |
| `qwen3-4b__afflora__r256__scale14__bias0.5__seed42` | 0.804469 | `qwen3-4b__afflora__r256__scale14__bias0.5__seed42__20260525-110543` |
| `qwen3-4b__afflora__r256__scale10__bias0.5__seed44` | 0.803246 | `qwen3-4b__afflora__r256__scale10__bias0.5__seed44__20260525-105835` |
| `qwen3-4b__afflora__r256__scale10__bias0.5__seed43` | 0.803152 | `qwen3-4b__afflora__r256__scale10__bias0.5__seed43__20260525-105834` |
| `qwen3-4b__afflora__r256__scale18__bias0.5__seed44` | 0.801266 | `qwen3-4b__afflora__r256__scale18__bias0.5__seed44__20260525-111310` |
| `qwen3-4b__afflora__r256__scale14__bias0.5__seed43` | 0.800612 | `qwen3-4b__afflora__r256__scale14__bias0.5__seed43__20260525-110549` |
| `qwen3-4b__afflora__r128__scale14__bias0.5__seed42` | 0.798356 | `qwen3-4b__afflora__r128__scale14__bias0.5__seed42__20260525-104350` |
| `qwen3-4b__afflora__r256__scale18__bias0.5__seed42` | 0.795566 | `qwen3-4b__afflora__r256__scale18__bias0.5__seed42__20260525-111306` |
| `qwen3-4b__afflora__r128__scale18__bias0.5__seed42` | 0.794299 | `qwen3-4b__afflora__r128__scale18__bias0.5__seed42__20260525-105109` |
| `qwen3-4b__afflora__r64__scale14__bias0.5__seed42` | 0.793261 | `qwen3-4b__afflora__r64__scale14__bias0.5__seed42__20260525-093227` |
| `qwen3-4b__afflora__r128__scale10__bias0.5__seed43` | 0.793255 | `qwen3-4b__afflora__r128__scale10__bias0.5__seed43__20260525-103627` |
| `qwen3-4b__afflora__r64__scale18__bias0.5__seed43` | 0.793107 | `qwen3-4b__afflora__r64__scale18__bias0.5__seed43__20260525-102905` |
| `qwen3-4b__afflora__r64__scale10__bias0.5__seed42` | 0.792315 | `qwen3-4b__afflora__r64__scale10__bias0.5__seed42__20260525-102149` |
| `qwen3-4b__afflora__r128__scale14__bias0.5__seed44` | 0.792156 | `qwen3-4b__afflora__r128__scale14__bias0.5__seed44__20260525-104400` |
| `qwen3-4b__afflora__r256__scale10__bias0.5__seed42` | 0.792014 | `qwen3-4b__afflora__r256__scale10__bias0.5__seed42__20260525-105826` |
| `qwen3-4b__afflora__r128__scale10__bias0.5__seed44` | 0.791749 | `qwen3-4b__afflora__r128__scale10__bias0.5__seed44__20260525-103627` |
| `qwen3-4b__afflora__r128__scale18__bias0.5__seed44` | 0.791528 | `qwen3-4b__afflora__r128__scale18__bias0.5__seed44__20260525-105120` |
| `qwen3-4b__afflora__r128__scale10__bias0.5__seed42` | 0.791185 | `qwen3-4b__afflora__r128__scale10__bias0.5__seed42__20260525-103619` |
| `qwen3-4b__afflora__r128__scale18__bias0.5__seed43` | 0.789442 | `qwen3-4b__afflora__r128__scale18__bias0.5__seed43__20260525-105116` |
| `qwen3-4b__afflora__r64__scale18__bias0.5__seed44` | 0.789296 | `qwen3-4b__afflora__r64__scale18__bias0.5__seed44__20260525-102907` |
| `qwen3-4b__afflora__r64__scale14__bias0.5__seed44` | 0.788526 | `qwen3-4b__afflora__r64__scale14__bias0.5__seed44__20260525-094242` |
| `qwen3-4b__afflora__r256__scale14__bias0.5__seed44` | 0.786752 | `qwen3-4b__afflora__r256__scale14__bias0.5__seed44__20260525-110554` |
| `qwen3-4b__afflora__r64__scale18__bias0.5__seed42` | 0.786369 | `qwen3-4b__afflora__r64__scale18__bias0.5__seed42__20260525-102901` |
| `qwen3-4b__afflora__r64__scale10__bias0.5__seed43` | 0.784720 | `qwen3-4b__afflora__r64__scale10__bias0.5__seed43__20260525-102149` |
| `qwen3-4b__afflora__r64__scale14__bias0.5__seed43` | 0.783886 | `qwen3-4b__afflora__r64__scale14__bias0.5__seed43__20260525-093524` |
| `qwen3-4b__afflora__r64__scale10__bias0.5__seed44` | 0.779498 | `qwen3-4b__afflora__r64__scale10__bias0.5__seed44__20260525-102149` |
| `qwen3-4b__afflora__r128__scale14__bias0.5__seed43` | 0.774368 | `qwen3-4b__afflora__r128__scale14__bias0.5__seed43__20260525-104356` |
| `qwen3-4b__frozen-base__eval-bs8__corpus-bs16__seed42` | 0.777304 | `qwen3-4b__frozen-base__eval-bs8__corpus-bs16__seed42__20260522-151419` |
| `qwen3-4b__hidden-lora__r4__seed42` | 0.781628 | `qwen3-4b__hidden-lora__r4__seed42__20260522-160124` |
| `qwen3-4b__hidden-lora__r64__seed42` | 0.779672 | `qwen3-4b__hidden-lora__r64__seed42__20260522-163059` |
| `qwen3-4b__hidden-lora__r32__seed42` | 0.776698 | `qwen3-4b__hidden-lora__r32__seed42__20260522-161621` |
| `qwen3-4b__hidden-lora__r64__seed44` | 0.775901 | `qwen3-4b__hidden-lora__r64__seed44__20260522-163314` |
| `qwen3-4b__hidden-lora__r8__seed42` | 0.769531 | `qwen3-4b__hidden-lora__r8__seed42__20260522-151419` |
| `qwen3-4b__hidden-lora__r32__seed43` | 0.769347 | `qwen3-4b__hidden-lora__r32__seed43__20260522-161644` |
| `qwen3-4b__hidden-lora__r16__seed43` | 0.768388 | `qwen3-4b__hidden-lora__r16__seed43__20260522-160924` |
| `qwen3-4b__hidden-lora__r8__seed43` | 0.767312 | `qwen3-4b__hidden-lora__r8__seed43__20260522-151419` |
| `qwen3-4b__hidden-lora__r16__seed42` | 0.758711 | `qwen3-4b__hidden-lora__r16__seed42__20260522-160906` |
| `qwen3-4b__hidden-lora__r8__seed44` | 0.754580 | `qwen3-4b__hidden-lora__r8__seed44__20260522-151419` |
| `qwen3-4b__hidden-lora__r32__seed44` | 0.749981 | `qwen3-4b__hidden-lora__r32__seed44__20260522-161654` |
| `qwen3-4b__hidden-lora__r64__seed43` | 0.746443 | `qwen3-4b__hidden-lora__r64__seed43__20260522-163140` |
| `qwen3-4b__hidden-lora__r4__seed43` | 0.744866 | `qwen3-4b__hidden-lora__r4__seed43__20260522-160124` |
| `qwen3-4b__hidden-lora__r4__seed44` | 0.734860 | `qwen3-4b__hidden-lora__r4__seed44__20260522-160124` |
| `qwen3-4b__hidden-lora__r16__seed44` | 0.730304 | `qwen3-4b__hidden-lora__r16__seed44__20260522-160933` |
| `qwen3-8b__afflora__r128__scale10__bias0.5__seed42` | 0.803287 | `qwen3-8b__afflora__r128__scale10__bias0.5__seed42__20260525-120731` |
| `qwen3-8b__afflora__r256__scale14__bias0.5__seed42` | 0.801323 | `qwen3-8b__afflora__r256__scale14__bias0.5__seed42__20260525-122853` |
| `qwen3-8b__afflora__r256__scale18__bias0.5__seed44` | 0.799963 | `qwen3-8b__afflora__r256__scale18__bias0.5__seed44__20260525-123338` |
| `qwen3-8b__afflora__r128__scale14__bias0.5__seed42` | 0.799012 | `qwen3-8b__afflora__r128__scale14__bias0.5__seed42__20260525-120739` |
| `qwen3-8b__afflora__r128__scale18__bias0.5__seed42` | 0.798583 | `qwen3-8b__afflora__r128__scale18__bias0.5__seed42__20260525-121814` |
| `qwen3-8b__afflora__r256__scale10__bias0.5__seed42` | 0.797094 | `qwen3-8b__afflora__r256__scale10__bias0.5__seed42__20260525-121818` |
| `qwen3-8b__afflora__r128__scale18__bias0.5__seed43` | 0.796217 | `qwen3-8b__afflora__r128__scale18__bias0.5__seed43__20260525-121814` |
| `qwen3-8b__afflora__r256__scale10__bias0.5__seed43` | 0.794094 | `qwen3-8b__afflora__r256__scale10__bias0.5__seed43__20260525-121825` |
| `qwen3-8b__afflora__r256__scale14__bias0.5__seed43` | 0.793495 | `qwen3-8b__afflora__r256__scale14__bias0.5__seed43__20260525-122855` |
| `qwen3-8b__afflora__r64__scale10__bias0.5__seed43` | 0.792792 | `qwen3-8b__afflora__r64__scale10__bias0.5__seed43__20260525-115646` |
| `qwen3-8b__afflora__r128__scale18__bias0.5__seed44` | 0.790583 | `qwen3-8b__afflora__r128__scale18__bias0.5__seed44__20260525-121815` |
| `qwen3-8b__afflora__r64__scale18__bias0.5__seed43` | 0.790166 | `qwen3-8b__afflora__r64__scale18__bias0.5__seed43__20260525-115646` |
| `qwen3-8b__afflora__r64__scale10__bias0.5__seed44` | 0.789896 | `qwen3-8b__afflora__r64__scale10__bias0.5__seed44__20260525-115646` |
| `qwen3-8b__afflora__r64__scale14__bias0.5__seed44` | 0.789615 | `qwen3-8b__afflora__r64__scale14__bias0.5__seed44__20260525-095001` |
| `qwen3-8b__afflora__r128__scale10__bias0.5__seed43` | 0.789148 | `qwen3-8b__afflora__r128__scale10__bias0.5__seed43__20260525-120731` |
| `qwen3-8b__afflora__r64__scale18__bias0.5__seed44` | 0.789145 | `qwen3-8b__afflora__r64__scale18__bias0.5__seed44__20260525-115646` |
| `qwen3-8b__afflora__r64__scale14__bias0.5__seed42` | 0.788928 | `qwen3-8b__afflora__r64__scale14__bias0.5__seed42__20260525-093515` |
| `qwen3-8b__afflora__r256__scale14__bias0.5__seed44` | 0.787926 | `qwen3-8b__afflora__r256__scale14__bias0.5__seed44__20260525-122906` |
| `qwen3-8b__afflora__r64__scale14__bias0.5__seed43` | 0.787224 | `qwen3-8b__afflora__r64__scale14__bias0.5__seed43__20260525-093952` |
| `qwen3-8b__afflora__r128__scale10__bias0.5__seed44` | 0.786977 | `qwen3-8b__afflora__r128__scale10__bias0.5__seed44__20260525-120732` |
| `qwen3-8b__afflora__r64__scale18__bias0.5__seed42` | 0.785443 | `qwen3-8b__afflora__r64__scale18__bias0.5__seed42__20260525-115646` |
| `qwen3-8b__afflora__r64__scale10__bias0.5__seed42` | 0.783697 | `qwen3-8b__afflora__r64__scale10__bias0.5__seed42__20260525-115646` |
| `qwen3-8b__afflora__r256__scale10__bias0.5__seed44` | 0.780896 | `qwen3-8b__afflora__r256__scale10__bias0.5__seed44__20260525-121825` |
| `qwen3-8b__afflora__r128__scale14__bias0.5__seed44` | 0.777962 | `qwen3-8b__afflora__r128__scale14__bias0.5__seed44__20260525-120741` |
| `qwen3-8b__afflora__r256__scale18__bias0.5__seed42` | 0.776146 | `qwen3-8b__afflora__r256__scale18__bias0.5__seed42__20260525-122908` |
| `qwen3-8b__afflora__r256__scale18__bias0.5__seed43` | 0.731161 | `qwen3-8b__afflora__r256__scale18__bias0.5__seed43__20260525-122913` |
| `qwen3-8b__afflora__r128__scale14__bias0.5__seed43` | 0.675881 | `qwen3-8b__afflora__r128__scale14__bias0.5__seed43__20260525-120740` |
| `qwen3-8b__frozen-base__eval-bs4__corpus-bs8__seed42` | 0.783019 | `qwen3-8b__frozen-base__eval-bs4__corpus-bs8__seed42__20260522-152121` |
| `qwen3-8b__frozen-base__eval-bs16__corpus-bs32__seed42` | 0.777613 | `qwen3-8b__frozen-base__eval-bs16__corpus-bs32__seed42__20260522-153349` |
| `qwen3-8b__hidden-lora__r32__seed42` | 0.813313 | `qwen3-8b__hidden-lora__r32__seed42__20260522-175608` |
| `qwen3-8b__hidden-lora__r16__seed44` | 0.795412 | `qwen3-8b__hidden-lora__r16__seed44__20260522-174349` |
| `qwen3-8b__hidden-lora__r64__seed42` | 0.794954 | `qwen3-8b__hidden-lora__r64__seed42__20260522-180839` |
| `qwen3-8b__hidden-lora__r16__seed43` | 0.793574 | `qwen3-8b__hidden-lora__r16__seed43__20260522-174344` |
| `qwen3-8b__hidden-lora__r32__seed44` | 0.793343 | `qwen3-8b__hidden-lora__r32__seed44__20260522-175622` |
| `qwen3-8b__hidden-lora__r4__seed44` | 0.792665 | `qwen3-8b__hidden-lora__r4__seed44__20260522-173116` |
| `qwen3-8b__hidden-lora__r16__seed42` | 0.791198 | `qwen3-8b__hidden-lora__r16__seed42__20260522-174334` |
| `qwen3-8b__hidden-lora__r32__seed43` | 0.790817 | `qwen3-8b__hidden-lora__r32__seed43__20260522-175612` |
| `qwen3-8b__hidden-lora__r64__seed43` | 0.790239 | `qwen3-8b__hidden-lora__r64__seed43__20260522-180845` |
| `qwen3-8b__hidden-lora__r8__seed44` | 0.788294 | `qwen3-8b__hidden-lora__r8__seed44__20260522-153349` |
| `qwen3-8b__hidden-lora__r4__seed43` | 0.787316 | `qwen3-8b__hidden-lora__r4__seed43__20260522-173116` |
| `qwen3-8b__hidden-lora__r8__seed42` | 0.783846 | `qwen3-8b__hidden-lora__r8__seed42__20260522-153349` |
| `qwen3-8b__hidden-lora__r4__seed42` | 0.780443 | `qwen3-8b__hidden-lora__r4__seed42__20260522-173116` |
| `qwen3-8b__hidden-lora__r64__seed44` | 0.774263 | `qwen3-8b__hidden-lora__r64__seed44__20260522-180856` |
| `qwen3-8b__hidden-lora__r8__seed43` | 0.774135 | `qwen3-8b__hidden-lora__r8__seed43__20260522-153349` |
