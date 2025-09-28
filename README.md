#  KV Caching Transformer

This project implements a **decoder-only Transformer** (from scratch in PyTorch) with support for **KV (Key-Value) caching** during autoregressive generation.  
It demonstrates both **correctness** (matching reference logits) and **efficiency gains** (speedup with caching).

---

## 📂 Project Structure
KV_caching/
│── decoder.py # Main implementation (Transformer + Attention + KV Cache)
│── model_state_dict.pt # Pre-trained model weights
│── test_cases.json # Evaluation test cases
│── transformer_env/ # Python virtual environment (optional)
│── README.md # Project documentation


Evaluate without cache
python3 decoder.py --mode evaluate
Evaluate with KV cache
python3 decoder.py --mode kv_evaluate
Benchmark performance
python3 decoder.py --mode benchmark

Example output:
Seq Length: 10,   Without KV Cache: 0.0105s, With KV Cache: 0.0061s, Speedup: 1.71x
Seq Length: 50,   Without KV Cache: 0.0117s, With KV Cache: 0.0060s, Speedup: 1.97x
Seq Length: 100,  Without KV Cache: 0.0134s, With KV Cache: 0.0061s, Speedup: 2.18x
Seq Length: 500,  Without KV Cache: 0.0404s, With KV Cache: 0.0062s, Speedup: 6.54x
Seq Length: 1000, Without KV Cache: 0.1208s, With KV Cache: 0.0060s, Speedup: 20.05x
