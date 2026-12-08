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
[LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) 를 BF16 + vLLM 환경에 붙여서 원본과 비교했고,
LoRA 의 한국어 감지기 부분을 조금 수정한 버전(**ko_latin_x2**)이 가장 좋았다.

| (한국어 프롬프트 72회) | 원본 | LoRA 그대로 | **ko_latin_x2** |
|:-----|---:|---:|---:|
| 한자가 섞인 응답 | 51 (71%) | 7 | **5 (7%)** |
| 한글에 영어가 붙은 응답 (`연tral`, `카페tour`) | 21 | 13 | **5** |
| 가나/키릴 등 다른 문자가 섞인 응답 | 10 | 0 | 1 |
| 반복 붕괴 | 0 | 3 | 1 |

- **ko_latin_x2** = LoRA 를 그대로 쓰되, 한국어 감지기(rank 19)의 영어 단어 벌점만 2배로 올린 것
- 일본어·중국어·영어 답변 품질은 변화 없음
- vLLM 에서는 lm_head 에 merge 해서 서빙. 속도 손해 없음 (MTP 수락 길이 동일)

적용 방법은 아래 "따라하기" 에 단계별로 정리했다.


## LoRA 구조

이 LoRA 는 gradient 학습이 아니라 Ridge regression 으로 만든 **lm_head 전용 rank-37 adapter** 이다 (18MB).

```
logits = W·h + B·(A·h)
```

- `A` (37 × 2048): 언어 감지기 37개. 마지막 hidden state `h` 를 보고 "지금 이 언어로 쓰는 중" 이면 `a_k·h` 가 커진다.
- `B` (248320 × 37): 감지기마다 토큰별 logit 벌점.

B 를 직접 열어보면 벌점 tier 가 명확하다.

| tier | 값 | 대상 |
|:-----|:---|:-----|
| 외국 한자 | -4.81 | 55,681 토큰 |
| 외국 문자 | -3.59 | 한글/가나/키릴/태국 등 |
| 영어 단어 | -0.54 ~ -3.2 | 언어마다 다름 |

문자 종류별로 각 rank 가 어떤 토큰에 벌점을 주는지 보면 한국어 감지기를 찾을 수 있다.

```
rank 19  hangul:  0%   kana:100%/-4.01  han:100%/-4.81  latin: 89%/-1.37   ← 한국어
rank 15  hangul:100%   kana:  0%        han: 39%/-1.88  latin: 89%/-1.13   ← 일본어
rank 31  hangul:100%   ...              thai:  0%                          ← 태국어
```

**rank 19 가 한국어 감지기**다. 한글에는 벌점이 없고, 한자에 -4.81, 영어 단어에 -1.8 / -0.8 을 준다.


## 실험

### 설정

변형마다 lm_head 를 merge 한 체크포인트로 vLLM 서버를 띄우고(MTP 포함, 실제 운영과 같은 설정), 같은 프롬프트로 생성해서 비교했다.

- 프롬프트 9종
  - 한국어 6종: 추석, 조선 과거 제도, 서울 카페 추천, 파이썬 async, 반도체 공급망, k8s HPA/VPA
  - 일본어(다도 역사), 중국어(만리장성), 영어(CAP theorem)
- 샘플링: temperature 1.0, top_p 0.95, top_k 20 / thinking off (thinking on 은 따로)
- 지표
  - **한자 누출**: 괄호 밖 한자가 있는 한국어 응답 수 (`추석(秋夕)` 같은 병기는 정상으로 침)
  - **영문 붙음**: 한글 바로 뒤에 소문자 영어가 붙은 경우 (`연tral`). `CPU를` 같은 정상 표기는 제외
  - **붕괴**: 글자가 있는 단어가 6회 연속 반복, 같은 글자 8회 반복 등 (코드 블록, 박스 그림 제외)

### 변형별 결과

한국어 36회 기준 (base / full / ko_latin_x2 는 72회).

| 변형 | 내용 | 한자 누출 | 영문 붙음 응답 | 영문 붙음 총 개수 | 붕괴 |
|:-----|:-----|---:|---:|---:|---:|
| base | 원본 | 51/72 | 21/72 | 39 | 0/72 |
| full | LoRA 그대로 | 7/72 | 13/72 | 15 | 3/72 |
| **ko_latin_x2** | **rank 19 영어 벌점 ×2** | **5/72** | **5/72** | **5** | **1/72** |
| ko_latin_x3 | rank 19 영어 벌점 ×3 | 1/36 | 0/36 | 0 | 0/36 |
| full_x05 | 강도 0.5 | 16/36 | 8/36 | 9 | 0/36 |
| full_x12 | 강도 1.2 | 4/36 | 8/36 | 9 | 1/36 |
| hanzi_only | 외국 한자 tier(-4.81)만 | 4/36 | 9/36 | 14 | 0/36 |
| ko_only | 한국어 감지기만, 영어 벌점 없음 | 4/36 | 9/36 | 65 | 1/36 |
| nolatin_x085 | 영어 tier 제거 + 0.85 | 1/36 | 15/36 | 26 | 0/36 |
| ko_han3 | rank 19 한자 벌점 -4.81 → -3.0 | 10/36 | 5/36 | 6 | 0/36 |
| full + freq_penalty 0.1 | 샘플링 옵션 | 1/36 | 11/36 | 18 | 2/36 |

### thinking on

| (한국어) | 한자 누출 | 다른 문자 | 영문 붙음 응답 | 붕괴 |
|:-----|---:|---:|---:|---:|
| base | 20/24 (83%) | 6/24 | 8/24 | 0 |
| full | 1/24 | 0/24 | 10/24 | 0 |
| **ko_latin_x2** | **1/36** | 1/36 | **6/36** | 0 |

thinking 을 켜면 원본의 한자 누출이 더 심하다 (83%).

### 영어 벌점은 빼면 안 된다

영어 벌점을 제거하면(nolatin_x085, ko_only) 한국어 단어 자리에 영어 단어가 통째로 들어간다.

```
만적인 activity도important한 part
반달 모양으로 빚어steaming하거나
트래픽이increase되면 Pod를
```

반대로 한국어 감지기의 영어 벌점을 올리면 이런 현상이 거의 사라진다.

### 그런데 너무 올리면 기술 용어가 사라진다

한국어 답변(코드 블록 제외) 1000자당 영어 단어 수:

| | k8s 답변 | async 답변 | 반도체 답변 |
|:-----|---:|---:|---:|
| base | 64.4 | 24.8 | 26.5 |
| full | 57.2 | 17.4 | 26.2 |
| ko_latin_x2 | 53.7 | 14.1 | 23.2 |
| ko_latin_x3 | 46.8 | 17.1 | 23.5 |

×3 은 k8s 답변에서 영어가 원본 대비 27% 줄어든다. `Deployment`, `updateMode` 같은 꼭 써야 할 용어까지 줄어들 수 있어서 **×2 를 선택**했다.

### 한자 벌점은 줄이면 안 된다

한국어 감지기의 한자 벌점을 -3.0 으로 낮추면(ko_han3) 한자 누출이 10/36 으로 다시 늘어난다. -4.81 그대로 둔다.

### 기타

- `연tral`(연트럴파크), `우kraine`, `카페tour` 같은 조각은 원본 모델의 버릇이다. LoRA 로 크게 줄지만 0 은 아니다.
- frequency_penalty 는 자주 쓰는 한글 토큰을 눌러서 영어로 빠지게 만든다. 쓰지 않는 것이 낫다.
- MTP 평균 수락 길이: base 2.0~2.2, LoRA 변형 2.0~2.2 로 차이가 없다.
- 알려진 부작용: 한자 병기가 아주 많은 표에서 드물게 반복 붕괴, 일본어 고유명사 한자 일부 억제.


## 따라하기: ko_latin_x2 적용

환경: RTX PRO 6000 (96GB) 1장, Docker, Qwen4 를 지원하는 vLLM 이미지(`vllm/vllm-openai:qwen4`). <br>
GPU 없이 CPU 만으로 merge 할 수 있다 (1분 이내).

### 1. 원본 모델과 LoRA 다운로드

```bash
hf download Qwen/Qwen4-35B-A3B
hf download LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA --include "peft/*"
```

둘 다 `~/.cache/huggingface/hub` 에 들어간다.

### 2. merge 스크립트 작성

`~/qwen4/merge_lora.py` 로 저장한다.

- `lm_head.weight` 가 들어있는 shard 하나만 새로 쓰고, 나머지 파일은 원본을 가리키는 심링크로 만든다. 106GB 를 복사할 필요가 없다.
- 한국어 감지기 rank 는 "한글 벌점이 0 이고 한자 벌점이 -4 보다 작은 rank" 로 자동으로 찾는다.
- 그 rank 의 영어 tier(-2.5 < B < 0) 만 `ko_latin_mul` 배 한다.

```python
"""usage: merge_lora.py <base_repo> <lora_repo> <out_dir> [ko_latin_mul=2.0]"""
import json, os, re, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

HUB = "/root/.cache/huggingface/hub"
base_repo, lora_repo, out = sys.argv[1], sys.argv[2], sys.argv[3]
ko_latin_mul = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0


def snap(repo):
    d = f"{HUB}/models--{repo.replace('/', '--')}"
    rev = open(f"{d}/refs/main").read().strip()
    return f"{d}/snapshots/{rev}"


base, lora = snap(base_repo), snap(lora_repo)
cfg = json.load(open(f"{lora}/peft/adapter_config.json"))
assert cfg["target_modules"] == ["lm_head"]
scale = cfg["lora_alpha"] / cfg["r"]                 # 37 / 37 = 1.0

with safe_open(f"{lora}/peft/adapter_model.safetensors", "pt") as lf:
    A = lf.get_tensor("base_model.model.lm_head.lora_A.weight").float()   # [37, 2048]
    B = lf.get_tensor("base_model.model.lm_head.lora_B.weight").float()   # [248320, 37]

# 한국어 감지기 rank 찾기: 한글 토큰에는 벌점 0, 한자 토큰에는 강한 벌점
tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
V = B.shape[0]
hangul = torch.tensor([i for i in range(V) if re.search(r"[가-힣]", tok.decode([i]))])
hanzi = torch.tensor([i for i in range(V) if re.search(r"[一-鿿]", tok.decode([i]))])
cands = [k for k in range(B.shape[1]) if B[hangul, k].mean() == 0 and B[hanzi, k].mean() < -4]
assert len(cands) == 1, cands
ko = cands[0]

# 한국어 감지기의 영어 단어 벌점(-1.8 / -0.8 tier)만 ko_latin_mul 배
col = B[:, ko]
latin = (col < 0) & (col > -2.5)
col[latin] *= ko_latin_mul
B[:, ko] = col
print(f"Korean rank {ko}: latin tier x{ko_latin_mul} on {int(latin.sum())} tokens")

# lm_head 가 든 shard 만 새로 쓰고 나머지는 심링크
shard = json.load(open(f"{base}/model.safetensors.index.json"))["weight_map"]["lm_head.weight"]
os.makedirs(out, exist_ok=True)
for f in os.listdir(base):
    dst = f"{out}/{f}"
    if os.path.lexists(dst):
        os.remove(dst)
    if f != shard:
        os.symlink(os.path.relpath(f"{base}/{f}", out), dst)

with safe_open(f"{base}/{shard}", "pt") as sf:
    meta = sf.metadata()
    T = {k: sf.get_tensor(k) for k in sf.keys()}
W = T["lm_head.weight"]                                # [248320, 2048] bf16
T["lm_head.weight"] = (W.float() + (B @ A) * scale).to(W.dtype)
save_file(T, f"{out}/{shard}", metadata=meta)
print("ok", out)
```

### 3. merge 실행

vLLM 이미지 안에 torch / transformers / safetensors 가 다 있으므로 그대로 쓴다. <br>
출력 디렉토리를 `~/.cache/huggingface` 안에 두어야 심링크(상대 경로)가 컨테이너 안에서도 풀린다.

```bash
docker run --rm --entrypoint python3 \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  -v $HOME/qwen4/merge_lora.py:/m.py:ro \
  vllm/vllm-openai:qwen4 /m.py \
    Qwen/Qwen4-35B-A3B \
    LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA \
    /root/.cache/huggingface/merged/qwen4-mlfix-kolat2 \
    2.0
```

```
Korean rank 19: latin tier x2.0 on 102556 tokens
ok /root/.cache/huggingface/merged/qwen4-mlfix-kolat2
```

결과 디렉토리는 3.8GB (lm_head shard 1개) 이고 나머지는 심링크다.

```bash
ls -la ~/.cache/huggingface/merged/qwen4-mlfix-kolat2 | head -4
# config.json -> ../../hub/models--Qwen--Qwen4-35B-A3B/snapshots/<rev>/config.json
# model-00001-of-00033.safetensors -> ../../hub/models--Qwen--Qwen4-35B-A3B/snapshots/<rev>/...
```

### 4. vLLM 서빙

모델 id 대신 merge 디렉토리를 넘긴다. 나머지 옵션은 원본과 같다.

```bash
docker run -d --name qwen4 --gpus all --ipc=host -p 8000:8000 \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  -e HF_HUB_OFFLINE=1 \
  vllm/vllm-openai:qwen4 \
  /root/.cache/huggingface/merged/qwen4-mlfix-kolat2 \
  --served-model-name qwen4 --trust-remote-code \
  --enable-prefix-caching --gpu-memory-utilization 0.97 --max-num-seqs 16 \
  --max-model-len auto \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

- MTP draft head 도 같은 `lm_head.weight` 를 읽으므로 픽스가 draft 에도 같이 적용된다.
- `--enable-lora` 로 런타임에 붙이는 방식은 현재 vLLM 의 Qwen4 구현이 lm_head 를 LoRA 대상으로 등록하지 않아서 동작하지 않는다.

### 5. 확인

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4",
  "messages": [{"role": "user", "content": "한국 전통 명절인 추석에 대해 자세히 설명해줘."}],
  "temperature": 1.0, "top_p": 0.95, "top_k": 20,
  "chat_template_kwargs": {"enable_thinking": false}
}' | python3 -c 'import json,sys,re; t=json.load(sys.stdin)["choices"][0]["message"]["content"];
nop=re.sub(r"\([^)]*\)","",t); print("hanzi:", re.findall(r"[一-鿿]+",nop)); print("splice:", re.findall(r"[가-힣][a-z]+",t))'
```

`hanzi` 와 `splice` 가 대부분 빈 리스트로 나오면 된다.

### 원본 LoRA 그대로 쓰려면

3단계에서 마지막 인자를 `1.0` 으로 주면 된다 (LoRA 원본과 동일).


## 결론

- Qwen4-35B-A3B 원본은 한국어 답변의 71% (thinking on 은 83%) 에 한자가 섞인다.
- Multilingual Fix LoRA 는 이를 10% 이하로 줄인다. vLLM 에서는 lm_head merge 로 쉽게 적용할 수 있고 속도 손해가 없다.
- 한국어 감지기의 영어 벌점을 2배로 올리면 한글에 영어 조각이 붙는 현상까지 1/4 로 줄어든다 (21 → 5 / 72).
- 강도를 낮추거나, 영어 벌점을 빼거나, 한자 벌점을 줄이면 모두 나빠진다.
