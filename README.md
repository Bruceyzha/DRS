# DRS: Deep Reinforcement Scheduler

DRS is a research artifact that studies joint GPU partitioning and request batching for multi-tenant inference serving. A Deep Deterministic Policy Gradient (DDPG) agent continuously reallocates GPU time slices (via NVIDIA Multi-Process Service, MPS) while each tenant runs a representative deep-learning workload.

![ITIF process](DRS.png)

This is the workflow of DRS, here is the three main parts in DRS: Request Handler, Partition Controller and Inference Processing.


---

## 1. Environment setup

1. Install a recent NVIDIA driver and CUDA toolkit. Enable MPS support on the GPU.
2. Create the project environment (CUDA 12.1 wheels by default):

	 ```bash
	 conda env create -f environment.yml
	 conda activate drs
	 ```

3. Enable NVIDIA MPS before launching DRS:

	 ```bash
	 bash enable_mps.sh
	 ```

	 Disable it afterwards if required:

	 ```bash
	 bash disable_mps.sh
	 ```

---

## 2. Repository layout (selected files)

| Path | Purpose |
| --- | --- |
| `manager.py` | Launches the partition scheduler plus all tenant processes (fixed or dynamic mode). |
| `partition_scheduler.py` | DDPG environment and agent wiring; communicates with tenants through multiprocessing queues. |
| `inference.py` | Tenant worker that loads a model, generates input batches and reports telemetry. |
| `argParser.py` | Shared runtime configuration for the scheduler and tenants. |
| `models/` | Lightweight stand-ins for the benchmark models discussed in the paper. |
| `shutdown.py` | Terminates background processes and cleans up MPS sessions. |

---

## 3. Running experiments

### 3.1 Fixed number of tenants

```bash
python manager.py \
	--num_inference 4 \
	--model_types "0,3,4,5" \
	--lambda_vals "120,100,10,60" \
	--outliers "True,False,False,False" \
	--descriptor fixed_run \
	--train True
```

- `--train True` forces the scheduler to start a fresh DDPG run (checkpoints stored under `./ckpt`).
- Set `--train False` to load `ckpt/ddpg_actor.pth` if it exists and jump straight to inference + optional online learning.
- Logs are written to `partition_log_<descriptor>_<timestamp>.log` and to the structured tree under `logs/<timestamp>/`.

Stop everything cleanly with:

```bash
python shutdown.py
```

### 3.2 Dynamic tenant experiments

```bash
python manager.py \
	--num_inference 2 \
	--model_types "0,3" \
	--lambda_vals "120,100" \
	--descriptor dynamic_demo \
	--dynamic \
	--train True
```

The manager periodically adds or removes tenants (capped at four concurrent workers by default). Each change notifies the scheduler so it can rebuild the DDPG agent with matching state/action dimensions.

### 3.3 Adjusting simulator behaviour

- Tenant workload parameters are exposed in `argParser.py` (e.g. `--episode`, `--baseline`, `--lambda_val`).
- Scheduler hyper-parameters such as `--convergence_threshold`, `--performance_threshold`, and `--online_learning` are also exposed there.
- Change model mixes by editing the `--model_types` list when invoking `manager.py`:
	- `0` – BERT-style sentence classification (sequence length 32).
	- `1` – ResNet-50 with ImageNet-sized inputs (3×224×224).
	- `2` – MobileNet with CIFAR-10 inputs (3×32×32).
	- `3` – DeepSpeech speech recognition.
	- `4` – Qwen-style large language model inference.
	- `5` – ViT-Base image classification.

---

## 4. Monitoring & logs

- All stdout/stderr from the scheduler and tenants are tee’d into the `partition_log_*.log` file referenced in the console output.
- Component-specific logs live in `logs/<timestamp>/<component>/` for detailed inspection.

---





