# Rebuild Config D Ablation Table

- Checkpoint: `experiments/model_rebuild/config_d_lr0005_l2_1e4_dim64_layers3/checkpoints/best_model.pt`
- Checkpoint epoch: 90
- Validation selection metric: ndcg@10
- Validation NDCG@10: 0.024105
- Test users: 198979
- Split: temporal leave-two-out
- Fixed ablation candidate pool: 100
- Tuned reranker candidate pool: 5000

| Model | hr@10 | ndcg@10 | precision@10 | recall@10 | map@10 | coverage@10 | intra_list_diversity@10 | novelty@10 | unique_recommended |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity | 0.0442 | 0.0222 | 0.004421 | 0.0442 | 0.0156 | 0.001838 | 0.7945 | 0.3134 | 161 |
| Genre content | 0.000734 | 0.000285 | 0.000073 | 0.000734 | 0.000153 | 0.0379 | 0.3867 | 0.9958 | 3319 |
| Rebuilt LightGCN Config D | 0.0448 | 0.0225 | 0.004476 | 0.0448 | 0.0158 | 0.003117 | 0.7848 | 0.3167 | 273 |
| Rebuilt LightGCN+genre | 0.0447 | 0.0224 | 0.004472 | 0.0447 | 0.0158 | 0.003094 | 0.7666 | 0.3238 | 271 |
| Rebuilt LightGCN+tag | 0.0469 | 0.0237 | 0.004689 | 0.0469 | 0.0167 | 0.003106 | 0.8027 | 0.3208 | 272 |
| Rebuilt LightGCN+weighted metadata graph | 0.0449 | 0.0226 | 0.004492 | 0.0449 | 0.0159 | 0.003083 | 0.7846 | 0.3175 | 270 |
| Rebuilt LightGCN+graph+diversity | 0.0451 | 0.0227 | 0.004509 | 0.0451 | 0.0160 | 0.003071 | 0.7999 | 0.3175 | 269 |
| Rebuilt tuned metadata graph | 0.0587 | 0.0304 | 0.005871 | 0.0587 | 0.0219 | 0.0103 | 0.7888 | 0.3934 | 900 |
