# Local Projects Directory (Git-Ignored)

Put local copies of personal or client product photos here:

```text
projects/
└── {project_name}/
    ├── raw_photos/      # 5-15 smartphone product photos (NEVER committed to Git)
    ├── lora_weights/    # Downloaded .safetensors backups (NEVER committed to Git)
    └── outputs/         # Downloaded commercial renders & pitch boards (NEVER committed to Git)
```

> **Privacy Rule:** Everything inside `projects/` (except this `README.md`) and all image/model extensions (`*.jpg`, `*.png`, `*.webp`, `*.safetensors`) are blocked by `.gitignore` and audited by `python3 scripts/verify.py`.
