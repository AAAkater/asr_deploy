# 部署文档

## FunASR CPU版 中文实时语音听写服务

### 启动容器

```bash
# 1. 创建日志文件（必须在 docker compose up 之前存在，否则 Docker 会将其创建为目录）
touch ./funasr-runtime-resources/log.txt

# 2. （可选）创建热词文件
echo "阿里巴巴 20" > ./funasr-runtime-resources/models/hotwords.txt

# 3. 启动容器
docker compose up -d
```

### 启动 FunASR 服务（进入容器手动启动）

```bash
# 进入容器
docker exec -it funasr-server bash

# 启动服务
cd /workspace/FunASR/runtime
nohup bash run_server_2pass.sh \
  --download-model-dir /workspace/models \
  --vad-dir damo/speech_fsmn_vad_zh-cn-16k-common-onnx \
  --model-dir damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx \
  --online-model-dir damo/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online-onnx \
  --punc-dir damo/punc_ct-transformer_zh-cn-common-vad_realtime-vocab272727-onnx \
  --lm-dir damo/speech_ngram_lm_zh-cn-ai-wesp-fst \
  --itn-dir thuduj12/fst_itn_zh \
  --certfile 0 \
  --hotword /workspace/models/hotwords.txt \
  > log.txt 2>&1 &

# 查看日志（宿主机直接 tail，无需 docker exec）
tail -f ./funasr-runtime-resources/log.txt
```

> **端口说明**：容器内服务监听 `10095`，宿主机映射为 `10096`。客户端连接时用宿主机端口 `10096`。

---

## 客户端使用

### 安装依赖

```bash
uv sync
```

### 麦克风实时识别

```bash
# 已通过 --certfile 0 关闭 SSL，需加 --no-ssl
uv run asr_stream_client.py --host localhost --port 10096 --mode online --no-ssl

# 2pass 模式（在线流式 + 离线修正）
uv run asr_stream_client.py --host localhost --port 10096 --mode 2pass --no-ssl
```

### 音频文件识别

```bash
uv run asr_stream_client.py \
  --host localhost --port 10096 \
  --audio_in /path/to/audio.wav \
  --mode offline \
  --no-ssl
```

支持 `.wav`、`.pcm` 格式。

### 批量 SCP 文件识别

```bash
uv run asr_stream_client.py \
  --host localhost --port 10096 \
  --audio_in filelist.scp \
  --thread_num 4 \
  --no-ssl
```

SCP 文件每行格式：`<utt_id> <音频路径>`

### 保存结果到文件

```bash
uv run asr_stream_client.py --audio_in audio.wav --output_dir ./results --no-ssl
```

### 客户端参数速查

| 参数                 | 默认值      | 说明                                     |
| -------------------- | ----------- | ---------------------------------------- |
| `--host`             | `localhost` | 服务器地址                               |
| `--port`             | `10095`     | 服务端口（本部署使用 `10096`）           |
| `--mode`             | `2pass`     | 识别模式：`offline` / `online` / `2pass` |
| `--ssl` / `--no-ssl` | `--ssl`     | WebSocket 加密开关                       |
| `--itn` / `--no-itn` | `--itn`     | 逆文本归一化                             |
| `--audio_in`         | 无          | 音频文件路径（不传则用麦克风）           |
| `--audio_fs`         | `16000`     | 采样率                                   |
| `--hotword`          | 无          | 热词文件路径                             |
| `--thread_num`       | `1`         | SCP 模式并行进程数                       |
| `--output_dir`       | 无          | 结果输出目录                             |

---

### 关闭 FunASR 服务

```bash
# 查看进程
docker exec funasr-server ps -x | grep funasr-wss-server-2pass

# 终止进程
docker exec funasr-server kill -9 <PID>
```

### 关闭容器

```bash
docker compose down
```

### 修改模型及其他参数

需先在容器内关闭 FunASR 服务，然后重新执行启动命令并修改对应参数。

模型需为 [ModelScope](https://modelscope.cn) 中的 ASR/VAD/PUNC 模型，或从 ModelScope 模型 finetune 后的模型。

#### 常用参数

| 参数                   | 说明                        | 示例                                                                          |
| ---------------------- | --------------------------- | ----------------------------------------------------------------------------- |
| `--model-dir`          | ASR 模型                    | `damo/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx`        |
| `--vad-dir`            | VAD 模型                    | `damo/speech_fsmn_vad_zh-cn-16k-common-onnx`                                  |
| `--punc-dir`           | 标点模型                    | `damo/punc_ct-transformer_zh-cn-common-vad_realtime-vocab272727-onnx`         |
| `--online-model-dir`   | 流式模型                    | `damo/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online-onnx` |
| `--lm-dir`             | 语言模型                    | `damo/speech_ngram_lm_zh-cn-ai-wesp-fst`                                      |
| `--itn-dir`            | 逆文本正则化                | `thuduj12/fst_itn_zh`                                                         |
| `--port`               | 服务端口号（容器内）        | `10095`                                                                       |
| `--decoder-thread-num` | 推理线程数                  | `<decoder thread num>`                                                        |
| `--io-thread-num`      | IO 线程数                   | `<io thread num>`                                                             |
| `--certfile`           | SSL 证书，设为 `0` 关闭 SSL | `0`                                                                           |
| `--hotword`            | 热词文件路径                | `/workspace/models/hotwords.txt`                                              |

#### 可选 ASR 模型

| 模型                                                                              | 特性                                  |
| --------------------------------------------------------------------------------- | ------------------------------------- |
| `iic/SenseVoiceSmall-onnx`                                                        | SenseVoiceSmall，含语种/情感/事件信息 |
| `damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx`   | 带时间戳                              |
| `damo/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404-onnx` | nn 热词                               |

#### 修改流程

1. 关闭服务：`docker exec funasr-server kill -9 <PID>`
2. 进入容器：`docker exec -it funasr-server bash`
3. 修改 `nohup bash run_server_2pass.sh ...` 命令中的参数，重新执行
4. `exit` 退出容器

#### 热词配置

热词文件位于 `./funasr-runtime-resources/models/hotwords.txt`，格式为每行 `热词 权重`：

```
阿里巴巴 20
智能语音 15
```

- 热词长度建议不超过 10 字
- 个数建议不超过 1k
- 权重范围 1~100

---

## Qwen3-ASR 实时对话部署

### 启动 vLLM 服务

```bash
docker compose up -d vllm
```

服务启动后监听 `8000` 端口，提供 OpenAI Realtime API 兼容的 WebSocket 接口。

### 客户端使用 (vllm_asr.py)

`vllm_asr.py` 通过 WebSocket 连接 vLLM Realtime API，支持麦克风实时流式识别和 WAV 文件离线识别。

#### 安装依赖

依赖已在 `pyproject.toml` 中配置，直接使用：

```bash
uv sync
```

#### 麦克风实时识别

```bash
uv run vllm_asr.py --mic --host localhost --port 8000
```

按 `Ctrl+C` 停止。

#### 音频文件识别

```bash
uv run vllm_asr.py --file audio.wav --host localhost --port 8000
```

支持任意采样率的 WAV 文件（自动重采样到 16kHz），支持单声道/立体声。

#### 带认证的用法

```bash
uv run vllm_asr.py --mic --api-key sk-xxxxx
```

API Key 通过 `--api-key` 传入，会以 `Authorization: Bearer` 头附加到 WebSocket 连接。

#### 指定模型

```bash
uv run vllm_asr.py --mic --model Qwen/Qwen3-ASR-1.7B
```

默认模型为 `Qwen/Qwen3-ASR-1.7B`。

#### 列出可用麦克风

```bash
uv run vllm_asr.py --list-devices
```

#### 选择指定麦克风

```bash
uv run vllm_asr.py --mic --device 2
```

#### 参数速查

| 参数             | 默认值                | 说明                        |
| ---------------- | --------------------- | --------------------------- |
| `--mic`          | -                     | 麦克风实时模式              |
| `--file`         | 无                    | WAV 文件路径                |
| `--host`         | `localhost`           | vLLM 服务器地址             |
| `--port`         | `8000`                | vLLM 服务器端口             |
| `--model`        | `Qwen/Qwen3-ASR-1.7B` | 模型名称                    |
| `--api-key`      | 无                    | 可选 API Key（Bearer 认证） |
| `--device`       | 无                    | PyAudio 输入设备索引        |
| `--list-devices` | -                     | 列出可用音频输入设备并退出  |
| `--chunk-ms`     | `60`                  | 音频块大小（毫秒）          |

> **注意**：部分 Linux 麦克风设备不支持 16kHz 采样率，程序会自动探测可用采样率并进行实时重采样。
