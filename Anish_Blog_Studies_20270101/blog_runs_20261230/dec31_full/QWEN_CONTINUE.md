# Safely continuing after a system-memory pause

Schedule 72 in qwen02 matched the archived Qwen logits exactly and recorded three complete independent first-step measurements. Its system memory guard stopped the job before the fourth baseline measurement and before any schedule-72 document learning. The worker's stack records a controlled MemoryError. Original records, including safeguards and times, remain under qwen02.

The qwen03 continuation verifies initial logits bit for bit, then imports the three prior records with SHA-256 checks. Its only outstanding untreated update for seed 72 uses the second independent batch with natural logits. Everything after that follows the original procedure. Workers wait for 3 consecutive samples of at least 4,100 MiB free system RAM, 8,500 MiB free VRAM and temperature below 84 °C before starting. Existing in-process memory, temperature and elapsed-time checks remain active. The cumulative 900-second worker time budget includes the interrupted worker and the first schedule. A continuation script cannot resample an existing model update.

Results belong to one diagnostic. The merged records retain the original per-schedule outputs and can be checked against qwen01 and qwen02. Model and hyperparameter settings remain unchanged.
