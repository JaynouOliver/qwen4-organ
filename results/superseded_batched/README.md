Superseded. These Qwen 4 runs used states computed 8 prompts at a time. Qwen 4's states depend slightly on the batch
(see batch_test.py), so everything was rerun one prompt at a time, as the mlx-vlm library itself does. Kept for the record.
