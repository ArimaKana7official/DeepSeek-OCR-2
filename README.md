# DeepSeek-OCR-2（vLLM）-推理指导

- [概述](#概述)
- [推理环境准备](#推理环境准备)
- [快速上手](#快速上手)
  - [环境配置](#环境配置)
  - [获取权重](#获取权重)
  - [DeepSeek-OCR-2模型推理](#deepseek-ocr-2模型推理)
  - [性能测试](#性能测试)
  - [精度测试](#精度测试)
  - [结果展示](#精度结果)

---

# 概述

DeepSeek-OCR-2 是 DeepSeek 推出的端到端文档解析视觉语言模型，无需额外版面分析模型即可直接将文档图像或 PDF 解析为结构化 Markdown。

本文档介绍了 DeepSeek-OCR-2 模型基于 vLLM-Ascend 的部署流程，包括推理环境准备、模型部署、性能测试与精度验证，旨在帮助用户快速完成模型部署和验证。

- 版本说明：

```
url=https://www.modelscope.cn/models/deepseek-ai/DeepSeek-OCR-2
model_name=DeepSeek-OCR-2
```

# 推理环境准备

- 该模型需要以下插件与驱动
- 仅支持 950PR

**表 1**  版本配套表

| 配套          | 版本       | 环境准备指导                                                                                   |
| :------------ | :--------- | :--------------------------------------------------------------------------------------------- |
| 固件与驱动    | 25.7.rc1.6 | [Pytorch框架推理环境准备](https://www.hiascend.com/document/detail/zh/ModelZoo/pytorchframework/pies) |
| CANN          | 9.2.1      | -                                                                                              |
| Python        | 3.12.16    | -                                                                                              |
| vLLM-Ascend   | 0.30.0     | -                                                                                              |
| PyTorch       | 2.10.0     | -                                                                                              |

# 快速上手

## 环境配置

1. 拉取源码

```
git clone https://github.com/ArimaKana7official/DeepSeek-OCR-2.git
cd DeepSeek-OCR-2
```

2. 拉取镜像

```
# 复用vllm基础镜像或参考vllm-ascend社区文档搭建vllm环境：
docker pull quay.io/ascend/vllm-ascend:nightly-releases-v0.30.0-a5
```

3. 在容器内安装依赖并应用patch

```
pip install -r requirements.txt
workdir=$(pwd)
source_path=$(pip show vllm-ascend | grep Location | awk '{print $2}')
cd ${source_path}/
git apply ${workdir}/vllm_ascend_deepseek_ocr2_a5.patch
cd ${workdir}
```

## 获取权重

下载 DeepSeek-OCR-2 [模型权重](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-OCR-2)，并放置于本地目录 `DeepSeek-OCR-2`

```
mkdir DeepSeek-OCR-2
modelscope download --model deepseek-ai/DeepSeek-OCR-2 --local_dir ./DeepSeek-OCR-2
```

## DeepSeek-OCR-2模型推理

### 启动vLLM服务

```
export TOKENIZERS_PARALLELISM=false
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export TASK_QUEUE_ENABLE=1
export OMP_NUM_THREADS=1

vllm serve ./DeepSeek-OCR-2/ \
          --host 0.0.0.0 \
          --served-model-name deepseekocr2 \
          --trust-remote-code \
          --tensor-parallel-size 1 \
          --port 1055 \
          --max-model-len 8192 \
          --max-num-seqs 256 \
          --no-enable-prefix-caching \
          --gpu-memory-utilization 0.8 \
          --async-scheduling \
          --disable-log-stats \
          --disable-uvicorn-access-log \
          --allowed-local-media-path / \
          --logits-processors vllm.model_executor.models.deepseek_ocr:NGramPerReqLogitsProcessor \
          --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256]}' \
          --additional-config '{"enable_cpu_binding":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_qknorm_rope":false,"enable_npugraph_ex":true,"enable_static_kernel":true,"enable_super_kernel":true}}' \
          --mm-processor-cache-gb 0
```

### 发送请求

服务启动后，可以使用 OpenAI API 客户端进行查询

```python
from openai import OpenAI

client = OpenAI(
    api_key="EMPTY",
    base_url="http://127.0.0.1:1055/v1",
    timeout=3600
)

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {
                    "url": "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/paddleocr_vl_demo.png"
                }
            },
            {
                "type": "text",
                "text": "<|grounding|>Convert the document to markdown."
            }
        ]
    }
]

response = client.chat.completions.create(
    model="deepseekocr2",
    messages=messages,
    temperature=0.0,
    extra_body={
        "skip_special_tokens": False,
        "vllm_xargs": {
            "ngram_size": 30,
            "window_size": 90,
            "whitelist_token_ids": [128821, 128822],
        },
    },
)
print(f"Generated text: {response.choices[0].message.content}")
```

### 单图推理示例

使用示例图片“[paddleocr_vl_demo.png](https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/paddleocr_vl_demo.png)”执行端到端推理：

```
wget https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/paddleocr_vl_demo.png
python infer.py
```

## 性能测试

复用 [AISBench](https://github.com/AISBench/benchmark) 工具参考 [使用 AISBench](https://docs.vllm.ai/projects/ascend/zh-cn/v0.23.0/developer_guide/evaluation/using_ais_bench.html#execute-performance-evaluation) 进行多模态服务化性能压测：

1. 安装 AISBench 并准备 `TextVQA` 数据集（下载与绝对路径替换详见上述官方文档）：

```
git clone https://github.com/AISBench/benchmark.git
cd benchmark
pip3 install -e ./ --use-pep517
pip3 install -r requirements/api.txt requirements/extra.txt
```

2. 修改 `ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py`（设置 `path`、`model="deepseekocr2"`、`host_port=1055`、`stream=True`、`max_out_len=256`、`ignore_eos=True`、`temperature=0.0` 及并发数 `batch_size`），执行性能测试：

```
ais_bench --models vllm_api_stream_chat --datasets textvqa_gen_base64 --summarizer default_perf --mode perf
```

## 精度测试

### 获取数据集

创建数据集目录`OmniDocBenchV1.6`，下载多样性文档解析评测集`OmniDocBench`数据集的[pdfs和标注](https://opendatalab.com/OpenDataLab/OmniDocBench)，解压并放置在`OmniDocBenchV1.6`目录下
文件目录格式大致如下：
   ```
   📁 workdir
    ├── infer.py
    ├── ……
    └── 📁 OmniDocBenchV1.6
        ├── OmniDocBench.json
        └── 📁 pdfs
            └── ***.pdf
   ```
### 推理结果
运行测试脚本test_omnidocbench.py

```
python3 test_omnidocbench.py --data_dir=OmniDocBenchV1.6/pdfs
```
- 可选参数说明
  - data_dir: 数据集路径
  - output_path: markdown文件存放路径，默认为"OmniDocBenchV1.6_out_pdf/end2end"
  - vllm_ip: 模型对外接口，默认为"http://127.0.0.1:1055/v1"
  - model_name: 模型名称，默认为"deepseekocr2"

推理执行完成后，解析结果存放于`OmniDocBenchV1.6_out_pdf/end2end`目录。

### 测评环境构建
1. 获取测评源码并构建环境

    下文提供一种可参考的环境构建方法，更多详细环境构建方法请访问[OmniDocBench](https://github.com/opendatalab/OmniDocBench)

   - 安装OmniDocBench基础环境

   ```
   git clone https://github.com/opendatalab/OmniDocBench.git
   cd OmniDocBench
   git reset --hard 176a7813e41427d21acac3c243308cb2fdff9054
   conda create -n omnidocbench python=3.10
   conda activate omnidocbench
   pip install -r requirements.txt
   ```

   - 公式精度指标CDM需要额外安装环境

   step.1 install nodejs
   ```
   wget https://nodejs.org/dist/v16.13.1/node-v16.13.1-linux-arm64.tar.xz
   tar -xf node-v16.13.1-linux-arm64.tar.xz
   mv node-v16.13.1-linux-arm64/* /usr/local/nodejs/
   ln -s /usr/local/nodejs/bin/node /usr/local/bin
   ln -s /usr/local/nodejs/bin/npm /usr/local/bin
   node -v
   ```

   step.2 install imagemagic
   ```
   git clone https://github.com/ImageMagick/ImageMagick.git ImageMagick-7.1.2
   cd ImageMagick-7.1.2
   apt-get update && apt-get install -y libpng-dev zlib1g-dev libgs-dev libxml2-dev libfontconfig1-dev
   apt-get install -y ghostscript
   ./configure
   make
   sudo make install
   sudo ldconfig /usr/local/lib
   convert --version
   ```

   step.3 install latexpdf
   ```
   sudo apt-get install texlive-full
   ```

   step.4 install python requriements
   ```
   pip install -r metrics/cdm/requirements.txt
   ```

2. 测评配置修改

   修改`OmniDocBench`测评代码中的config文件，具体来说，我们使用端到端测评配置，修改configs/end2end.yaml文件中的ground_truth的data_path为下载的OmniDocBench.json路径，修改prediction的data_path中提供整理的推理结果的文件夹路径，如下：
   ```
   # -----以下是需要修改的部分 -----
   ...
   dataset:
     dataset_name: end2end_dataset
     ground_truth:
       data_path: ../OmniDocBenchV1.6/OmniDocBench.json
     prediction:
       data_path: ../OmniDocBenchV1.6_out_pdf/end2end
   ```

3. 精度测量结果

   配置好config文件后，只需要将config文件作为参数传入，运行以下代码即可进行评测：
   ```
   python pdf_validation.py --config ./configs/end2end.yaml
   ```
   评测结果将会存储在result目录下，Overall指标的计算方式为:
   $$\text{Overall} = \frac{(1-\textit{Text Edit Distance}) \times 100 + \textit{Table TEDS} +\textit{Formula CDM}}{3}$$

   运行overall_metric.py可以得到精度结果：
   ```
   python ../overall_metric.py
   ```

## 精度结果

在 OmniDocBenchV1.6 数据集上的精度为：

|模型|硬件|overall|官方精度|
|------|------|------|------|
|DeepSeek-OCR-2|950PR|91.49%|90.25%|

## 模型推理性能

|模型|硬件|并发数|TTFT(ms)|TPOT(ms)|E2EL(ms)|Output TPS(tok/s)|Total TPS(tok/s)|
|------|------|------|------|------|------|------|------|
|DeepSeek-OCR-2|950PR|1|120.0|1.7|541.4|472.08|2410.64|
|DeepSeek-OCR-2|950PR|16|622.2|6.1|2187.1|1856.26|9513.11|
|DeepSeek-OCR-2|950PR|32|807.2|11.3|3694.7|2187.76|11346.59|
|DeepSeek-OCR-2|950PR|64|1003.9|20.8|6319.0|2547.09|13254.90|
|DeepSeek-OCR-2|950PR|128|1967.9|37.0|11396.4|2787.18|14495.77|
|DeepSeek-OCR-2|950PR|256|9860.9|50.9|22842.7|2610.58|13538.51|
