from datasets import load_dataset, DatasetDict
from pathlib import Path

out_dir = Path('datasets/swebench_lite_shard_0_of_15')
print('out_dir', out_dir.resolve(), flush=True)
if not out_dir.exists():
    ds = load_dataset('princeton-nlp/SWE-bench_Lite')
    shard = ds['test'].shard(num_shards=15, index=0, contiguous=True)
    out = DatasetDict({'test': shard})
    out.save_to_disk(out_dir.as_posix())
    print('saved', out_dir, flush=True)
else:
    print('exists', out_dir, flush=True)
