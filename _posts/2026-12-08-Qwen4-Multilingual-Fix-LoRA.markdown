---
layout: post
title:  "Qwen4-35B-A3B 한국어 중국어 섞임 - Multilingual Fix LoRA 실험"
date:   2026-12-08 01:00:00
categories: "llm"
asset_path: /assets/images/
tags: ['qwen4', 'lora', 'vllm']
---

## 요약

Qwen4-35B-A3B 는 한국어로 답할 때 중간중간 중국어 한자가 섞여 나온다. <br>
[LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) 를 BF16 + vLLM 환경에 붙여서 원본과 비교했다.

- 한국어 응답 중 한자가 섞인 응답: **24/36 → 2/36**
- 한글 단어에 영어가 붙어 나오는 현상(`연tral`, `카페tour`): **16개 → 8개**
- 대신 드물게(1/36) 반복 붕괴가 생기고, 일본어 고유명사 한자 일부를 억제한다.

결론: **LoRA 를 수정하지 않고 그대로(scale 1.0) lm_head 에 merge 해서 쓰는 것이 가장 좋았다.** 강도를 낮추거나 영어 tier 를 빼면 오히려 나빠진다.


## LoRA 구조

이 LoRA 는 gradient 학습이 아니라 Ridge regression 으로 만든 **lm_head 전용 rank-37 adapter** 이다 (18MB).

```
logits = W·h + B·(A·h)
```

- `A` (37 × 2048): 언어 감지기 37개. 마지막 hidden state `h` 를 보고 "지금 이 언어로 쓰는 중" 이면 `a_k·h` 가 커진다.
- `B` (248320 × 37): 감지기마다 토큰별 logit 벌점.

B 를 직접 열어보면 tier 가 명확하다.

| tier | 값 | 대상 |
|:-----|:---|:-----|
| 외국 한자 | -4.81 | 55,681 토큰 |
| 외국 문자 | -3.59 | 한글/가나/키릴/태국 등 |
| 영어 단어 | -0.54 ~ -3.2 | 언어마다 다름 |

스크립트별로 각 rank 가 무엇을 벌점 주는지 보면 한국어 감지기를 찾을 수 있다.

```
rank 19  hangul:  0%   kana:100%/-4.01  han:100%/-4.81  latin: 89%/-1.37
rank 15  hangul:100%   kana:  0%        han: 39%/-1.88  ...   ← 일본어
rank 31  hangul:100%   ...              thai: 0%              ← 태국어
```

**rank 19 가 한국어 감지기**다. 한글에는 벌점이 없고, 한자에 -4.81, 영어 단어에 -1.8/-0.8 을 준다. <br>
나머지 36개 rank 는 전부 한글에 -3.59 를 준다.


## vLLM 에 적용: lm_head merge

이 LoRA 는 lm_head 하나만 건드리므로, 런타임 LoRA 대신 가중치에 미리 합치는 것이 가장 간단하다.

```
W' = W + (alpha / r) · B @ A
```

106GB 체크포인트 전체를 복사할 필요 없이, `lm_head.weight` 가 들어있는 shard 하나만 새로 쓰고 나머지는 원본으로 심링크한다.

```python
import json, os, sys, glob, torch
from safetensors import safe_open
from safetensors.torch import save_file

peft, out = sys.argv[1], sys.argv[2]
base = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*"))[0]
cfg = json.load(open(f"{peft}/adapter_config.json"))
scale = cfg["lora_alpha"] / cfg["r"]
shard = json.load(open(f"{base}/model.safetensors.index.json"))["weight_map"]["lm_head.weight"]

os.makedirs(out, exist_ok=True)
for f in os.listdir(base):
    if f != shard:
        os.symlink(os.path.relpath(f"{base}/{f}", out), f"{out}/{f}")

with safe_open(f"{peft}/adapter_model.safetensors", "pt") as lf:
    A = lf.get_tensor("base_model.model.lm_head.lora_A.weight").float()
    B = lf.get_tensor("base_model.model.lm_head.lora_B.weight").float()
with safe_open(f"{base}/{shard}", "pt") as sf:
    meta = sf.metadata()
    T = {k: sf.get_tensor(k) for k in sf.keys()}

W = T["lm_head.weight"]
T["lm_head.weight"] = (W.float() + (B @ A) * scale).to(W.dtype)
save_file(T, f"{out}/{shard}", metadata=meta)
```

- 새로 쓰는 파일은 3.8GB 하나이고 13초 정도 걸린다.
- vLLM 에는 모델 id 대신 이 디렉토리를 넘긴다: `vllm serve ./qwen4-mlfix --served-model-name qwen4 ...`
- MTP speculative decoding 의 draft head 도 같은 `lm_head.weight` 를 읽으므로 픽스가 같이 적용된다.
- 참고로 vLLM 의 `--enable-lora` 로 붙이면 Qwen4 모델 클래스가 lm_head 를 LoRA 대상으로 등록하지 않아 로딩이 실패한다.


## 실험 설정

변형마다 merge 체크포인트를 만들어 서버를 띄우고(MTP 포함), 같은 프롬프트로 생성해서 비교했다.

- 프롬프트 9종 × 6회
  - 한국어 6종: 추석, 조선 과거 제도, 서울 카페 추천, 파이썬 async, 반도체 공급망, k8s HPA/VPA
  - 일본어(다도 역사), 중국어(만리장성), 영어(CAP theorem)
- 샘플링: temperature 1.0, top_p 0.95, top_k 20
- 지표
  - **한자 누출**: 괄호 밖 한자가 있는 한국어 응답 수 (`추석(秋夕)` 같은 병기는 정상으로 침)
  - **영문 붙음**: 한글 바로 뒤에 소문자 영어가 붙은 경우 (`연tral`). `CPU를` 같은 정상 표기는 제외
  - **붕괴**: 같은 단어 6회 연속, 같은 글자 8회 반복 등

비교한 변형:

| 변형 | 내용 |
|:-----|:-----|
| base | 원본 모델 |
| full | LoRA 그대로 (scale 1.0) |
| full_x05 | scale 0.5 |
| hanzi_only | 외국 한자 tier(-4.81)만 남김 |
| ko_only | 한국어 감지기(rank 19)만, 영어 tier 제거 |
| nolatin_x085 | 영어 tier(\|B\|<2.5) 제거 + scale 0.85 |


## 결과

| 변형 | 한자 누출 (/36) | 영문 붙음 응답 (/36) | 영문 붙음 총 개수 | 한국어 붕괴 (/36) |
|:-----|---:|---:|---:|---:|
| base | 24 | 11 | 16 | 2 |
| **full** | **2** | **7** | **8** | **1** |
| full_x05 | 16 | 8 | 9 | 1 |
| hanzi_only | 4 | 9 | 14 | 3 |
| ko_only | 4 | 9 | 65 | 4 |
| nolatin_x085 | 1 | 15 | 26 | 3 |

### 영어 tier 는 빼면 안 된다

영어 벌점을 제거한 변형(nolatin_x085, ko_only)에서는 한국어 단어 자리에 영어 단어가 통째로 들어간다.

```
만적인 activity도important한 part
반달 모양으로 빚어steaming하거나
트래픽이increase되면 Pod를
어떤 스타일의 caf을preferred하는지
```

LoRA 의 영어 tier 가 "한국어 문장에 영어 단어가 끼어드는 것" 을 막고 있다.

### 영문 조각은 원본 모델의 버릇

`연tral`(연트럴파크), `우kraine`, `카페tour`, `인sta그래머틱한` 같은 조각은 **원본 모델에서도** 나온다.
full LoRA 는 이것을 절반으로 줄인다.

```
# base (원본)
연남동 (연tral Park 앞)
로컬 감성 카페와 소품shop이 공존
러-우kraine 전쟁
```

### full LoRA 의 부작용

- 한자 병기가 빽빽한 문맥에서 한자를 막으면서 반복 붕괴가 생긴 경우가 있었다.

```
문과 급제자(文科及第, 장원·NDAR·NDAR 등) ... NDARNDAR NDARNDAR NDARNDAR ...
```

- 일본어에서 다도 유파 이름(表千家·裏千家 등)의 한자 일부를 억제해서 `SHOW 家` 로 바뀐 경우가 있었다.
- 중국어 답변은 영향이 없었다 (한자 비율 0.70 동일).


## 결론

- 한국어 한자 누출을 없애는 목적이라면 **원본 LoRA 를 scale 1.0 으로 그대로 merge** 하는 것이 가장 좋다.
- 강도를 0.5 로 낮추면 한자 누출 억제 효과가 거의 사라진다 (24 → 16).
- 영어 tier 를 제거하면 한국어 문장에 영어 단어가 섞이는 문제가 원본보다 심해진다.
- 영문 조각(`연tral`)은 원본 모델의 버릇이라 LoRA 로 완전히 없앨 수는 없지만 절반으로 줄어든다.
- 일본어 고유명사 한자나 한자 병기가 많은 한국어 글에서는 부작용이 있을 수 있다.
- vLLM 에서는 runtime LoRA 대신 lm_head shard 하나만 바꾸는 merge 가 간단하고, MTP draft head 까지 같이 적용된다.
