# Train the probe student on Talapas

Trains `Qwen/Qwen2.5-1.5B-Instruct` with LoRA on the 500-repo Haiku labels (3,522 train / 420 valid examples), then merges the adapter. Replace `<...>` with your values.

## 1. Copy files from your Mac (about 50 MB)
```bash
cd ~/asmg
ssh <you>@<talapas-login-host> 'mkdir -p ~/asmg/experiments/probe_data ~/asmg/data/probe/student'
scp experiments/probe_data/{train_peft.py,train.sbatch} <you>@<talapas-login-host>:~/asmg/experiments/probe_data/
scp data/probe/student/{train,valid}.jsonl <you>@<talapas-login-host>:~/asmg/data/probe/student/
```

## 2. One-time setup on a login node
```bash
python3 -m venv ~/asmg-venv
~/asmg-venv/bin/pip install torch "transformers>=4.46" peft     # if this fails: `module avail cuda python`, load one, retry
# download the base model now (compute nodes may have no internet)
HF_HOME=$HOME/hf-cache ~/asmg-venv/bin/python -c \
  "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen2.5-1.5B-Instruct')"
```
The model (about 3 GB) goes in your home directory. (`/projects/<user>` does not exist on Talapas; project folders are named after the lab.)
Check the install worked: `~/asmg-venv/bin/python -c "import torch, transformers, peft; print(torch.__version__, transformers.__version__)"`.
Also put the `module load <python module>` you used into `train.sbatch` (the line marked FILL IN).

## 3. Fill in train.sbatch
```bash
sacctmgr show assoc user=$USER format=account%30    # -> --account=
sinfo -o "%P %G %l"                                 # -> --partition= (one that lists A100 GPUs)
```
Edit `~/asmg/experiments/probe_data/train.sbatch`. For a specific GPU use `--gres=gpu:a100:1`.

## 4. Submit and watch
```bash
cd ~/asmg && sbatch experiments/probe_data/train.sbatch
squeue -u $USER
tail -f probe-student-<jobid>.log       # train loss every 10 steps, validation every 100
```
About 220 optimizer steps per epoch, 2 epochs (untested on a GPU; the time limit is 6 h).
Memory: batch 1 x accum 16, 8704-token window, gradient checkpointing; fits an A100 80GB.

## 5. Copy the result back
```bash
mkdir -p ~/asmg/out/probe-student
scp -r <you>@<talapas-login-host>:~/asmg/out/probe-student/merged  ~/asmg/out/probe-student/
scp -r <you>@<talapas-login-host>:~/asmg/out/probe-student/adapter ~/asmg/out/probe-student/
```
The merged model is about 3 GB. Then locally: `mlx_lm.convert --hf-path out/probe-student/merged -q`.

## If something goes wrong
- Loss `nan`: an example had no target tokens; the trainer drops over-long examples instead of truncating, so this shouldn't happen. Send the log.
- Out of memory: lower `--accum` won't help; lower `MAX_LEN` in `train_peft.py` only if you accept dropping the longest merge examples.
- The final merge-and-save step is the one part not tested on this Mac (its disk was full). If it fails after training, the LoRA adapter in `out/probe-student/adapter` is already saved and can be merged separately.

## Run 2: Qwen3.5-0.8B and 2B on the gpt-oss labels

Labels: `data/probe/gptoss/chunks.jsonl` (openai/gpt-oss-120b, 498 repos), converted with
`to_chat.py --src data/probe/gptoss/chunks.jsonl --out data/probe/student-gptoss --model openai/gpt-oss-120b`
(3,486 train / 411 valid rows; tokenizer check: nothing dropped at 8,704 tokens).

1. Copy: `scp experiments/probe_data/{train_peft.py,train.sbatch} <you>@<host>:~/asmg/experiments/probe_data/` and `scp -r data/probe/student-gptoss <you>@<host>:~/asmg/data/probe/`.
2. Login node: `~/asmg-venv/bin/pip install -U torch transformers peft` (Qwen3.5 needs a recent transformers), then download both bases (see `train.sbatch` header).
3. **Smoke test first** (Qwen3.5 is a hybrid linear-attention model and has not been run through `train_peft.py`): submit with `EXTRA="--max-steps 5"` (command in the `train.sbatch` header) and check the log for a loss, peak memory and seconds/step. If it is slow or out of memory at 8.7k tokens, send the log before launching the full jobs.
4. Full jobs: one `sbatch` per size (commands in the header). Copy `out/q35-0.8b/{adapter,merged}` back and convert with `mlx_lm.convert --hf-path out/q35-0.8b/merged -q`.
5. Evaluate against the gpt-oss labels of the test repos, not the Haiku ones: `eval_student.py` still reads `data/probe/chunks.jsonl` and `data/probe/student/split.json` (Haiku), so it needs pointing at the gpt-oss files first.
