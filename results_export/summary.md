# Results export

## Evaluations (greedy; accuracy %)

| run | checkpoint | dataset | correct/total | accuracy |
|---|---|---|---|---|
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | ckpt-000005 | gsm8k | 1074/1320 | 81.36 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | ckpt-000010 | gsm8k | 1089/1320 | 82.50 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | ckpt-000015 | gsm8k | 1104/1320 | 83.64 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | ckpt-000020 | gsm8k | 1104/1320 | 83.64 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | ckpt-000025 | gsm8k | 1127/1320 | 85.38 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | ckpt-000030 | gsm8k | 1130/1320 | 85.61 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | ckpt-000035 | gsm8k | 1137/1320 | 86.14 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | ckpt-000040 | gsm8k | 1135/1320 | 85.98 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | ckpt-000035 | humaneval-upstream (pass@1) | 69/164 | 42.07 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | ckpt-000035 | math500-upstream | 195/500 | 39.00 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | ckpt-000035 | mbpp-upstream (pass@1) | 207/500 | 41.40 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | ckpt-000005 | gsm8k | 1062/1320 | 80.45 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | ckpt-000010 | gsm8k | 1092/1320 | 82.73 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | ckpt-000015 | gsm8k | 1103/1320 | 83.56 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | ckpt-000020 | gsm8k | 1112/1320 | 84.24 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | ckpt-000025 | gsm8k | 1139/1320 | 86.29 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | ckpt-000030 | gsm8k | 1139/1320 | 86.29 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | ckpt-000035 | gsm8k | 1144/1320 | 86.67 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | ckpt-000035 | humaneval-upstream (pass@1) | 70/164 | 42.68 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | ckpt-000035 | math500-upstream | 210/500 | 42.00 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | ckpt-000005 | math500 | 191/500 | 38.20 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | ckpt-000010 | math500 | 194/500 | 38.80 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | ckpt-000015 | math500 | 194/500 | 38.80 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | ckpt-000020 | math500 | 193/500 | 38.60 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | ckpt-000005 | math500-ankner | 198/500 | 39.60 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | ckpt-000010 | math500-ankner | 197/500 | 39.40 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | ckpt-000015 | math500-ankner | 197/500 | 39.40 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | ckpt-000020 | math500-ankner | 201/500 | 40.20 |
| models | LLaDA-8B-Instruct | gsm8k | 1030/1320 | 78.03 |
| models | LLaDA-Instruct-JustGRPO | gsm8k | 1173/1320 | 88.86 |
| models | LLaDA-8B-Instruct | math500 | 200/500 | 40.00 |
| models | LLaDA-8B-Instruct | math500-ankner | 198/500 | 39.60 |

## Training steps

| run | step | reward | grad_norm | sampled_groups | accepted_groups | valid_candidate_rate | reused_groups | gate_rejected_groups | dlogp_abs |
|---|---|---|---|---|---|---|---|---|---|
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 1 | 0.8398 | 0.4135 | 96 | 32 | 0.542 |  |  | 0.0097 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 2 | 0.8102 | 0.402 | 108 | 32 | 0.537 |  |  | 0.0211 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 3 | 0.7867 | 0.4108 | 92 | 32 | 0.565 |  |  | 0.0099 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 4 | 0.8329 | 0.3718 | 92 | 32 | 0.533 |  |  | 0.0196 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 5 | 0.858 | 0.4161 | 184 | 32 | 0.408 |  |  | 0.0128 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 6 | 0.8117 | 0.3854 | 152 | 32 | 0.48 |  |  | 0.0108 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 7 | 0.8438 | 0.4056 | 136 | 32 | 0.456 |  |  | 0.0117 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 8 | 0.8457 | 0.396 | 128 | 32 | 0.414 |  |  | 0.0088 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 9 | 0.8477 | 0.4202 | 128 | 32 | 0.43 |  |  | 0.0112 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 10 | 0.8556 | 0.401 | 116 | 32 | 0.422 |  |  | 0.0151 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 11 | 0.827 | 0.4247 | 112 | 32 | 0.446 |  |  | 0.0094 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 12 | 0.8984 | 0.4153 | 192 | 32 | 0.307 |  |  | 0.0121 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 13 | 0.8418 | 0.3978 | 128 | 32 | 0.445 |  |  | 0.0137 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 14 | 0.8617 | 0.4157 | 160 | 32 | 0.375 |  |  | 0.0123 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 15 | 0.8849 | 0.4096 | 152 | 32 | 0.382 |  |  | 0.01 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 16 | 0.8552 | 0.4505 | 164 | 32 | 0.384 |  |  | 0.0148 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 17 | 0.8765 | 0.5048 | 164 | 32 | 0.396 |  |  | 0.0106 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 18 | 0.8893 | 0.4189 | 244 | 32 | 0.32 |  |  | 0.0167 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 19 | 0.8828 | 0.435 | 192 | 32 | 0.328 |  |  | 0.0178 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 20 | 0.8864 | 0.4527 | 164 | 32 | 0.323 |  |  | 0.0131 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 21 | 0.8501 | 0.4306 | 176 | 32 | 0.381 |  |  | 0.0108 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 22 | 0.9098 | 0.4084 | 140 | 32 | 0.3 |  |  | 0.0108 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 23 | 0.9062 | 0.4565 | 160 | 32 | 0.312 |  |  | 0.0112 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 24 | 0.8958 | 0.4912 | 240 | 32 | 0.3 |  |  | 0.0189 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 25 | 0.9167 | 0.418 | 240 | 32 | 0.3 |  |  | 0.0116 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 26 | 0.8874 | 0.4401 | 172 | 32 | 0.302 |  |  | 0.0113 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 27 | 0.9306 | 0.4502 | 216 | 32 | 0.255 |  |  | 0.0125 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 28 | 0.9144 | 0.4306 | 200 | 32 | 0.27 |  |  | 0.02 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 29 | 0.9201 | 0.4264 | 252 | 32 | 0.246 |  |  | 0.0129 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 30 | 0.9236 | 0.4755 | 288 | 32 | 0.257 |  |  | 0.0115 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 31 | 0.9288 | 0.4489 | 316 | 32 | 0.231 |  |  | 0.0116 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 32 | 0.9129 | 0.643 | 224 | 32 | 0.259 |  |  | 0.0109 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 33 | 0.9335 | 0.4117 | 340 | 32 | 0.215 |  |  | 0.0092 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 34 | 0.9245 | 0.4366 | 260 | 32 | 0.285 |  |  | 0.011 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 35 | 0.9287 | 0.4158 | 284 | 32 | 0.225 |  |  | 0.0132 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 36 | 0.9228 | 0.4654 | 264 | 32 | 0.25 |  |  | 0.007 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 37 | 0.9415 | 0.4462 | 440 | 32 | 0.189 |  |  | 0.0125 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 38 | 0.9453 | 0.4232 | 288 | 32 | 0.205 |  |  | 0.0127 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 39 | 0.9447 | 0.4566 | 416 | 32 | 0.178 |  |  | 0.0105 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 40 | 0.9395 | 0.4507 | 448 | 32 | 0.196 |  |  | 0.0278 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 1 | 0.8398 | 0.4019 | 96 | 32 | 0.542 |  |  | 0.009 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 2 | 0.7991 | 0.4183 | 112 | 32 | 0.527 |  |  | 0.0162 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 3 | 0.8114 | 0.3961 | 112 | 32 | 0.518 |  |  | 0.0051 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 4 | 0.826 | 0.4024 | 148 | 32 | 0.473 |  |  | 0.0181 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 5 | 0.8551 | 0.4056 | 132 | 32 | 0.432 |  |  | 0.0132 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 6 | 0.8082 | 0.3929 | 116 | 32 | 0.526 |  |  | 0.0119 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 7 | 0.8398 | 0.4172 | 128 | 32 | 0.445 |  |  | 0.0168 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 8 | 0.8768 | 0.4035 | 140 | 32 | 0.414 |  |  | 0.0117 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 9 | 0.8653 | 0.3952 | 116 | 32 | 0.414 |  |  | 0.0205 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 10 | 0.8306 | 0.4341 | 124 | 32 | 0.444 |  |  | 0.0142 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 11 | 0.8438 | 0.4099 | 136 | 32 | 0.449 |  |  | 0.0088 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 12 | 0.8956 | 0.4238 | 176 | 32 | 0.312 |  |  | 0.012 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 13 | 0.8426 | 0.3767 | 112 | 32 | 0.438 |  |  | 0.0094 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 14 | 0.8631 | 0.3934 | 136 | 32 | 0.404 |  |  | 0.0119 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 15 | 0.875 | 0.3952 | 144 | 32 | 0.382 |  |  | 0.0115 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 16 | 0.8842 | 0.3636 | 136 | 32 | 0.397 |  |  | 0.0111 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 17 | 0.8714 | 0.3815 | 104 | 32 | 0.413 |  |  | 0.0134 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 18 | 0.8766 | 0.435 | 156 | 32 | 0.385 |  |  | 0.0121 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 19 | 0.9035 | 0.3925 | 180 | 32 | 0.306 |  |  | 0.0122 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 20 | 0.868 | 0.3686 | 160 | 32 | 0.438 |  |  | 0.0095 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 21 | 0.8692 | 0.3947 | 152 | 32 | 0.368 |  |  | 0.0117 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 22 | 0.8916 | 0.4004 | 188 | 32 | 0.346 |  |  | 0.01 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 23 | 0.8883 | 0.3815 | 160 | 32 | 0.344 |  |  | 0.01 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 24 | 0.9069 | 0.4106 | 192 | 32 | 0.276 |  |  | 0.0103 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 25 | 0.9115 | 0.4016 | 216 | 32 | 0.296 |  |  | 0.0103 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 26 | 0.9002 | 0.405 | 208 | 32 | 0.312 |  |  | 0.0183 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 27 | 0.9267 | 0.3752 | 220 | 32 | 0.264 |  |  | 0.0067 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 28 | 0.924 | 0.3855 | 232 | 32 | 0.25 |  |  | 0.0167 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 29 | 0.9172 | 0.3868 | 216 | 32 | 0.264 |  |  | 0.0065 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 30 | 0.9186 | 0.4168 | 344 | 32 | 0.244 |  |  | 0.0066 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 31 | 0.9201 | 0.353 | 216 | 32 | 0.259 |  |  | 0.0059 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 32 | 0.9286 | 0.3706 | 252 | 32 | 0.222 |  |  | 0.0072 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 33 | 0.9207 | 0.4092 | 268 | 32 | 0.239 |  |  | 0.0139 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 34 | 0.9378 | 0.396 | 396 | 32 | 0.21 |  |  | 0.0146 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 35 | 0.934 | 0.3637 | 360 | 32 | 0.206 |  |  | 0.0095 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 1 | 0.5479 | 0.4318 | 180 | 32 | 0.244 | 18 | 103 | 0.0125 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 2 | 0.5234 | 0.4278 | 160 | 32 | 0.263 | 17 | 95 | 0.0248 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 3 | 0.5497 | 0.4762 | 176 | 32 | 0.261 | 18 | 100 | 0.0104 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 4 | 0.5633 | 0.4412 | 160 | 32 | 0.275 | 18 | 86 | 0.0179 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 5 | 0.5407 | 0.4573 | 132 | 32 | 0.28 | 11 | 75 | 0.0145 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 6 | 0.5654 | 0.4528 | 172 | 32 | 0.244 | 14 | 96 | 0.0085 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 7 | 0.577 | 0.4694 | 164 | 32 | 0.28 | 19 | 87 | 0.0109 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 8 | 0.5677 | 0.4704 | 120 | 32 | 0.3 | 16 | 62 | 0.0152 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 9 | 0.5906 | 0.4484 | 120 | 32 | 0.3 | 15 | 62 | 0.0151 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 10 | 0.589 | 0.4917 | 184 | 32 | 0.255 | 18 | 100 | 0.0151 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 11 | 0.5847 | 0.4888 | 124 | 32 | 0.331 | 13 | 60 | 0.0135 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 12 | 0.6107 | 0.4335 | 184 | 32 | 0.228 | 10 | 92 | 0.0113 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 13 | 0.6127 | 0.4677 | 152 | 32 | 0.263 | 10 | 75 | 0.0109 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 14 | 0.623 | 0.4665 | 128 | 32 | 0.375 | 19 | 54 | 0.0122 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 15 | 0.6268 | 0.45 | 140 | 32 | 0.243 | 18 | 65 | 0.0131 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 16 | 0.6328 | 0.4663 | 112 | 32 | 0.304 | 19 | 49 | 0.0102 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 17 | 0.621 | 0.4797 | 156 | 32 | 0.276 | 20 | 76 | 0.0102 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 18 | 0.614 | 0.4737 | 136 | 32 | 0.279 | 14 | 66 | 0.0129 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 19 | 0.6629 | 0.4837 | 132 | 32 | 0.288 | 13 | 53 | 0.0104 |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 20 | 0.6344 | 0.4762 | 172 | 32 | 0.285 | 19 | 75 | 0.0152 |

## Pseudo-label quality during training (uses reference answers; analysis only)

Source 'rank 0' = only the groups printed by rank 0 (can be a fixed subset of the questions); 'all ranks' = every sampled group. Reward acc = share of rollouts whose reward equals their correctness.

| run | step | source | groups | rollout acc | label acc (all) | contested | label acc (contested) | absolute-majority groups | label acc (absolute majority) | reward acc |
|---|---|---|---|---|---|---|---|---|---|---|
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 1 | rank 0 | 24 | 81.2 | 95.8 | 15 | 93.3 | 12 | 100.0 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 2 | rank 0 | 27 | 70.4 | 74.1 | 17 | 58.8 | 12 | 75.0 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 3 | rank 0 | 23 | 72.8 | 87.0 | 15 | 80.0 | 10 | 90.0 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 4 | rank 0 | 23 | 76.1 | 87.0 | 13 | 76.9 | 9 | 88.9 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 5 | rank 0 | 46 | 81.0 | 89.1 | 20 | 75.0 | 14 | 85.7 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 6 | rank 0 | 38 | 75.3 | 78.9 | 18 | 61.1 | 12 | 83.3 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 7 | rank 0 | 34 | 82.4 | 88.2 | 15 | 73.3 | 9 | 100.0 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 8 | rank 0 | 32 | 83.2 | 90.6 | 10 | 70.0 | 6 | 66.7 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 9 | rank 0 | 32 | 73.8 | 81.2 | 15 | 60.0 | 7 | 71.4 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 10 | rank 0 | 29 | 86.2 | 96.6 | 12 | 91.7 | 8 | 100.0 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 11 | rank 0 | 28 | 79.0 | 85.7 | 12 | 66.7 | 7 | 85.7 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 12 | rank 0 | 48 | 83.1 | 85.4 | 15 | 53.3 | 9 | 88.9 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 13 | rank 0 | 32 | 78.5 | 84.4 | 14 | 64.3 | 7 | 85.7 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 14 | rank 0 | 40 | 75.9 | 85.0 | 19 | 68.4 | 13 | 76.9 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 15 | rank 0 | 38 | 83.6 | 86.8 | 13 | 61.5 | 11 | 63.6 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 16 | rank 0 | 41 | 79.6 | 90.2 | 18 | 77.8 | 9 | 88.9 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 17 | rank 0 | 41 | 88.4 | 95.1 | 15 | 86.7 | 14 | 92.9 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 18 | rank 0 | 61 | 83.4 | 86.9 | 20 | 60.0 | 11 | 81.8 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 19 | rank 0 | 48 | 83.1 | 87.5 | 16 | 62.5 | 13 | 61.5 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 20 | rank 0 | 41 | 78.0 | 82.9 | 14 | 57.1 | 10 | 50.0 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 21 | rank 0 | 44 | 72.7 | 77.3 | 21 | 52.4 | 10 | 80.0 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 22 | rank 0 | 35 | 87.9 | 91.4 | 9 | 77.8 | 7 | 100.0 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 23 | rank 0 | 40 | 80.3 | 82.5 | 13 | 53.8 | 8 | 75.0 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 24 | rank 0 | 60 | 80.4 | 83.3 | 18 | 66.7 | 13 | 76.9 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 25 | rank 0 | 60 | 85.4 | 88.3 | 15 | 66.7 | 12 | 75.0 |  |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 26 | all ranks | 172 | 83.7 | 87.8 | 52 | 63.5 | 31 | 77.4 | 91.6 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 27 | all ranks | 216 | 88.0 | 90.7 | 55 | 70.9 | 43 | 81.4 | 92.8 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 28 | all ranks | 200 | 82.4 | 86.0 | 54 | 61.1 | 39 | 71.8 | 89.6 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 29 | all ranks | 252 | 83.9 | 84.5 | 62 | 45.2 | 43 | 60.5 | 88.6 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 30 | all ranks | 288 | 84.6 | 87.8 | 74 | 62.2 | 59 | 69.5 | 90.8 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 31 | all ranks | 316 | 85.4 | 87.3 | 73 | 60.3 | 53 | 73.6 | 90.3 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 32 | all ranks | 224 | 82.8 | 85.7 | 58 | 60.3 | 39 | 74.4 | 88.8 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 33 | all ranks | 340 | 85.1 | 87.6 | 73 | 63.0 | 55 | 70.9 | 90.0 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 34 | all ranks | 260 | 84.9 | 88.8 | 74 | 70.3 | 62 | 75.8 | 91.3 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 35 | all ranks | 284 | 84.6 | 87.3 | 64 | 60.9 | 50 | 66.0 | 89.6 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 36 | all ranks | 264 | 84.6 | 87.1 | 66 | 59.1 | 51 | 66.7 | 90.2 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 37 | all ranks | 440 | 86.5 | 89.1 | 83 | 62.7 | 62 | 71.0 | 91.3 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 38 | all ranks | 288 | 85.4 | 87.5 | 59 | 62.7 | 49 | 67.3 | 89.2 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 39 | all ranks | 416 | 87.5 | 89.4 | 74 | 62.2 | 53 | 73.6 | 91.6 |
| gsm8k_ar_t0.6_lr5e-6_majvote_dynamic_seed1997 | 40 | all ranks | 448 | 83.5 | 85.7 | 88 | 55.7 | 66 | 62.1 | 88.2 |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 1 | rank 0 | 24 | 81.2 | 100.0 | 15 | 100.0 | 12 | 100.0 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 2 | rank 0 | 28 | 69.6 | 82.1 | 15 | 66.7 | 8 | 50.0 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 3 | rank 0 | 28 | 78.6 | 89.3 | 15 | 80.0 | 9 | 100.0 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 4 | rank 0 | 37 | 76.4 | 86.5 | 20 | 75.0 | 14 | 92.9 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 5 | rank 0 | 33 | 79.2 | 84.8 | 15 | 66.7 | 8 | 100.0 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 6 | rank 0 | 29 | 71.1 | 79.3 | 18 | 72.2 | 14 | 85.7 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 7 | rank 0 | 32 | 82.8 | 90.6 | 13 | 84.6 | 8 | 100.0 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 8 | rank 0 | 35 | 84.6 | 94.3 | 13 | 84.6 | 10 | 80.0 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 9 | rank 0 | 29 | 83.2 | 93.1 | 11 | 81.8 | 7 | 71.4 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 10 | rank 0 | 31 | 75.8 | 87.1 | 18 | 77.8 | 11 | 90.9 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 11 | rank 0 | 34 | 79.4 | 82.4 | 12 | 50.0 | 7 | 57.1 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 12 | rank 0 | 44 | 81.2 | 90.9 | 18 | 77.8 | 11 | 81.8 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 13 | rank 0 | 28 | 76.3 | 82.1 | 14 | 64.3 | 8 | 100.0 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 14 | rank 0 | 34 | 79.0 | 85.3 | 15 | 66.7 | 11 | 72.7 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 15 | rank 0 | 36 | 87.2 | 94.4 | 12 | 83.3 | 10 | 90.0 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 16 | rank 0 | 34 | 83.5 | 88.2 | 13 | 69.2 | 9 | 77.8 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 17 | rank 0 | 26 | 82.7 | 88.5 | 9 | 66.7 | 6 | 66.7 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 18 | rank 0 | 39 | 90.7 | 97.4 | 12 | 91.7 | 11 | 90.9 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 19 | rank 0 | 45 | 80.6 | 86.7 | 15 | 66.7 | 11 | 72.7 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 20 | rank 0 | 40 | 84.1 | 87.5 | 16 | 68.8 | 13 | 84.6 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 21 | rank 0 | 38 | 76.6 | 78.9 | 11 | 45.5 | 6 | 50.0 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 22 | rank 0 | 47 | 81.1 | 91.5 | 18 | 77.8 | 11 | 72.7 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 23 | rank 0 | 40 | 81.6 | 87.5 | 15 | 66.7 | 7 | 100.0 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 24 | rank 0 | 48 | 80.2 | 83.3 | 13 | 61.5 | 6 | 100.0 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 25 | rank 0 | 54 | 81.2 | 85.2 | 16 | 75.0 | 11 | 90.9 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 26 | rank 0 | 52 | 85.6 | 90.4 | 15 | 73.3 | 12 | 83.3 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 27 | rank 0 | 55 | 87.3 | 90.9 | 8 | 75.0 | 6 | 66.7 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 28 | rank 0 | 58 | 86.0 | 89.7 | 14 | 71.4 | 10 | 80.0 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 29 | rank 0 | 54 | 82.4 | 87.0 | 16 | 75.0 | 13 | 76.9 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 30 | rank 0 | 86 | 87.6 | 88.4 | 20 | 50.0 | 10 | 70.0 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 31 | rank 0 | 54 | 82.2 | 85.2 | 14 | 57.1 | 8 | 75.0 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 32 | rank 0 | 63 | 83.9 | 85.7 | 18 | 55.6 | 14 | 71.4 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 33 | rank 0 | 67 | 91.0 | 94.0 | 15 | 73.3 | 13 | 84.6 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 34 | rank 0 | 99 | 88.0 | 89.9 | 14 | 64.3 | 9 | 77.8 |  |
| gsm8k_ar_t0.6_lr5e-6_wvote_dynamic_seed1997 | 35 | rank 0 | 90 | 87.6 | 90.0 | 19 | 63.2 | 13 | 69.2 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 1 | rank 0 | 45 | 40.6 | 53.3 | 35 | 42.9 | 14 | 42.9 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 2 | rank 0 | 40 | 26.6 | 30.0 | 34 | 20.6 | 9 | 44.4 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 3 | rank 0 | 44 | 34.4 | 45.5 | 37 | 35.1 | 8 | 62.5 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 4 | rank 0 | 40 | 40.9 | 52.5 | 32 | 46.9 | 14 | 64.3 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 5 | rank 0 | 33 | 19.7 | 24.2 | 32 | 25.0 | 10 | 50.0 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 6 | rank 0 | 43 | 35.8 | 39.5 | 34 | 26.5 | 8 | 75.0 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 7 | rank 0 | 41 | 38.4 | 43.9 | 34 | 32.4 | 16 | 43.8 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 8 | rank 0 | 30 | 26.7 | 30.0 | 27 | 25.9 | 9 | 44.4 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 9 | rank 0 | 30 | 31.2 | 40.0 | 25 | 32.0 | 9 | 44.4 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 10 | rank 0 | 46 | 35.1 | 41.3 | 37 | 29.7 | 9 | 55.6 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 11 | rank 0 | 31 | 42.7 | 51.6 | 25 | 48.0 | 14 | 71.4 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 12 | rank 0 | 46 | 26.1 | 28.3 | 37 | 18.9 | 9 | 44.4 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 13 | rank 0 | 38 | 38.5 | 42.1 | 30 | 26.7 | 12 | 41.7 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 14 | rank 0 | 32 | 43.0 | 46.9 | 25 | 32.0 | 17 | 41.2 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 15 | rank 0 | 35 | 23.2 | 25.7 | 29 | 20.7 | 9 | 55.6 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 16 | rank 0 | 28 | 42.0 | 42.9 | 19 | 26.3 | 8 | 62.5 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 17 | rank 0 | 39 | 33.0 | 33.3 | 29 | 10.3 | 8 | 12.5 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 18 | rank 0 | 34 | 45.2 | 50.0 | 24 | 29.2 | 11 | 45.5 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 19 | rank 0 | 33 | 29.5 | 30.3 | 25 | 16.0 | 10 | 30.0 |  |
| math500_ar_t0.6_lr5e-6_majvote_gate5_dynamic_seed1997 | 20 | rank 0 | 43 | 36.3 | 37.2 | 36 | 25.0 | 15 | 46.7 |  |
