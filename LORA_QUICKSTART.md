# LoRA Quick Reference Card

## 🚀 Quick Commands

### Train LoRA (Basic - 10-15 min)
```bash
bash examples/bayes_inverse_lora.sh
```

### Train LoRA (High Performance - 20-30 min)
```bash
bash examples/bayes_inverse_lora_high_perf.sh
```

### Check if Everything Works
```bash
uv run -m examples.test_lora_setup
```

### Evaluate Accuracy
```bash
bash autograder/auto_grader.sh
```

### Prepare Kaggle Submission
```bash
uv run -m examples.prep_submission_kaggle
```

---

## 📊 Expected Results

| Configuration | Trainable Params | Time (CPU) | Accuracy |
|--------------|------------------|------------|----------|
| Basic (rank=8) | ~0.3% | 10-15 min | 80-85% |
| High-perf (rank=16) | ~0.5% | 20-30 min | 85-90% |

---

## 🎯 Key Parameters

### Quick Adjustments
```bash
uv run -m examples.bayes_inverse_lora \
  --rank 16              # ↑ capacity (4,8,16,32)
  --num_iterations 400   # ↑ training time
  --batch_size 4         # ↓ if out of memory
  --learning_rate 2e-4   # ↑ if converging slowly
```

### Target Layers
```bash
--lora_targets "q_proj,v_proj"              # Fast (default)
--lora_targets "q_proj,k_proj,v_proj,o_proj"  # Better
--lora_targets "q_proj,v_proj,gate_proj,up_proj,down_proj"  # Best
```

---

## 🔍 Troubleshooting

### Out of Memory
```bash
--batch_size 2 --max_seq_len 256 --rank 4
```

### Low Accuracy
```bash
--num_iterations 400 --rank 16 --lora_targets "q_proj,k_proj,v_proj,o_proj"
```

### Checkpoint Not Found
```bash
# Train first!
bash examples/bayes_inverse_lora.sh
```

---

## 📁 Files You Need for Submission

```
examples/
├── ckpts/
│   └── lora_adapter.ckpt    ← Your trained model
├── bayes_inverse_lora.py    ← Training code
├── save_prob_example.py     ← Modified (auto-loads LoRA)
└── test_lora_setup.py       ← Verification

model/
└── lora.py                   ← LoRA implementation

bayes_inverse_probs/
├── train_n_val_dataset_probs.csv
└── test_dataset_probs.csv

report.pdf                     ← Your report
```

---

## 📝 Report Checklist

Include in your report:
- [ ] Explanation of LoRA method
- [ ] Parameter reduction statistics (from training output)
- [ ] Training curves (accuracy, loss over iterations)
- [ ] Comparison with baseline methods
- [ ] Ablation study (different ranks/targets)
- [ ] Final test accuracy

---

## 💡 Pro Tips

1. **Start small**: rank=8, 200 iterations
2. **Monitor closely**: Check validation accuracy every 10-20 iterations
3. **Experiment**: Try different ranks (4, 8, 16) and target layers
4. **Use prompts**: Add `--user_prompt` for better performance
5. **Save best**: Checkpoint saves automatically at best validation accuracy

---

## 📚 Documentation

- **Full Guide**: `LORA_README.md`
- **Implementation Summary**: `LORA_IMPLEMENTATION_SUMMARY.md`
- **Code Documentation**: `model/lora.py` (detailed docstrings)

---

## ⚡ One-Liner for Impatient People

```bash
bash examples/bayes_inverse_lora.sh && bash autograder/auto_grader.sh && uv run -m examples.prep_submission_kaggle
```

This trains, evaluates, and prepares your Kaggle submission in one command!
